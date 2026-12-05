import numpy as np

def boot_ci(x, rng, nb=4000, alpha=.05):
    x = np.asarray(x); b = rng.choice(x, (nb, len(x))).mean(1); return tuple(np.percentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)]))

def paired(a, b, rng, nb=10000):
    d = np.asarray(a) - np.asarray(b); m = d.mean(); lo, hi = boot_ci(d, rng, nb)
    perm = (rng.choice([-1, 1], (nb, len(d))) * d).mean(1); p = (np.sum(np.abs(perm) >= abs(m)) + 1) / (nb + 1)
    return dict(diff=float(m), lo=float(lo), hi=float(hi), p=float(p), dz=float(m / (d.std(ddof=1) + 1e-12)))

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.
    for r, j in enumerate(o): run = max(run, (len(ps) - r) * ps[j]); adj[j] = min(1., run)
    return adj

def cluster_bootstrap(stat_fn, clusters, rng, nb=2000):
    """Resample whole clusters (e.g. agents); stat_fn(idx_array_of_rows) -> float. Returns (point, lo, hi)."""
    clusters = np.asarray(clusters); u = np.unique(clusters); members = {c: np.where(clusters == c)[0] for c in u}
    pt = stat_fn(np.arange(len(clusters))); bs = []
    for _ in range(nb):
        pick = rng.choice(u, len(u)); idx = np.concatenate([members[c] for c in pick])
        v = stat_fn(idx)
        if np.isfinite(v): bs.append(v)
    if len(bs) < 2:                       # statistic undefined on (almost) every resample
        return float(pt), float("nan"), float("nan")
    return float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
