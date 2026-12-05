"""Offline analysis shared by all tiers. Input = records {tier, kind('ref'|'learned'), name, seed, entropy, p_true{spec_key: success prob}}.
Adaptive/fixed profiling is simulated by Binomial draws from each agent's measured p_true (agent behaviour is i.i.d. across episodes)."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import chi2, spearmanr
from .spec import KNAMES
from .inference import MixtureModel, summarize, deviance
from .stats import cluster_bootstrap


def build_A(records, keys, seeds=None, target=0.8):
    """Response matrix from reference-agent records (mean over ref seeds), then IID-calibrated: q_k mixes with uniform guessing."""
    raw = np.zeros((len(keys), 3)); counts = []
    for k, kind in enumerate(KNAMES):
        rs = [r for r in records if r["kind"] == "ref" and r["name"] == kind and (seeds is None or r["seed"] in seeds)]
        if not rs: raise ValueError(f"no reference records for '{kind}'")
        raw[:, k] = np.mean([[r["p_true"][key] for key in keys] for r in rs], 0); counts.append(len(rs))
    q = np.minimum(1.0, (target - .25) / np.maximum(raw[0] - .25, 1e-9))
    return q * raw + (1 - q) * .25, q, raw, counts

def ridge_loco(X, Y, groups, lam=1e-2):
    out = np.zeros_like(Y); groups = np.asarray(groups)
    for g in np.unique(groups):
        te = groups == g; tr = ~te; Xt = np.column_stack([np.ones(tr.sum()), X[tr]])
        B = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ Y[tr]); out[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ B
    return np.clip(out, 0, 1)

def profile_agents(records, A_diag, A_held, diag_specs, held_specs, n_diag=200, seed=0, delta=.05, grid_n=40):
    """Profile each *learned* agent with n_diag episodes per valid intervention; return a DataFrame + arrays for held-out prediction."""
    vidx = [i for i, s in enumerate(diag_specs) if s["valid"]]; vkeys = [diag_specs[i]["key"] for i in vidx]; hkeys = [s["key"] for s in held_specs]
    Av = A_diag[vidx]; models = {l: MixtureModel(Av, grid_n, l) for l in ("linear", "logit")}; idx = np.arange(len(vidx))
    learned = [r for r in records if r["kind"] == "learned"]; rows = []
    for j, rec in enumerate(learned):
        rng = np.random.default_rng([seed, j]); p = np.array([rec["p_true"][k] for k in vkeys]); y = rng.binomial(n_diag, p)
        fits = {}
        for l, m in models.items():
            ll = m.loglik(y, [n_diag] * len(idx), idx); fits[l] = (summarize(m, ll, delta), deviance(m, y, [n_diag] * len(idx), idx, ll))
        sel = min(fits, key=lambda l: fits[l][1])               # link chosen on DIAGNOSTIC data only
        crit = chi2.ppf(.95, len(idx) - 2)
        rows.append(dict(agent=f"{rec['name']}#{rec['seed']}", name=rec["name"], seed=rec["seed"], link=sel,
                         w_mech=fits[sel][0]["est"][0], w_short=fits[sel][0]["est"][1], w_prior=fits[sel][0]["est"][2],
                         dec=fits[sel][0]["dec_any"], dev_lin=fits["linear"][1], dev_logit=fits["logit"][1],
                         flag_lin=fits["linear"][1] > crit, flag_logit=fits["logit"][1] > crit, flag_sel=fits[sel][1] > crit,
                         iid=y[0] / n_diag, entropy=rec.get("entropy", np.nan),
                         y=y / n_diag, true_held=np.array([rec["p_true"][k] for k in hkeys]),
                         pred_lin=np.clip(models["linear"].predict_rows(A_held, fits["linear"][0]["est"]), 0, 1),
                         pred_logit=np.clip(models["logit"].predict_rows(A_held, fits["logit"][0]["est"]), 0, 1),
                         pred_sel=np.clip(models[sel].predict_rows(A_held, fits[sel][0]["est"]), 0, 1)))
    return pd.DataFrame(rows), vkeys

def predictive_table(df, vkeys, seed=0, nb=1500, margin=0.03):
    """Pooled over (agent, held-out shift). Cluster bootstrap over agents. Fitted ridge baseline is leave-one-condition-out."""
    na, nh = len(df), len(df.iloc[0]["true_held"]); Y = np.stack(df["true_held"].values); Yv = np.stack(df["y"].values)
    i4 = vkeys.index("I4") if "I4" in vkeys else 1
    preds = {
        "IID score": np.repeat(Yv[:, [0]], nh, 1), "ordinary OOD (I4 label shift)": np.repeat(Yv[:, [i4]], nh, 1),
        "mean diagnostic score (unfitted)": np.repeat(Yv[:, 1:].mean(1, keepdims=True), nh, 1),
        "multi-shift ridge (fitted, LOCO)": ridge_loco(Yv, Y, df["name"].values),
        "CAPID linear": np.stack(df["pred_lin"].values), "CAPID logit": np.stack(df["pred_logit"].values), "CAPID selected": np.stack(df["pred_sel"].values),
    }
    agent = np.repeat(np.arange(na), nh); rng = np.random.default_rng(seed); rows = []
    for k, P in preds.items():
        pv, yv = P.ravel(), Y.ravel()
        rm = cluster_bootstrap(lambda ix: float(np.sqrt(np.mean((pv[ix] - yv[ix]) ** 2))), agent, rng, nb)
        sp = cluster_bootstrap(lambda ix: spearmanr(pv[ix], yv[ix])[0] if (np.std(pv[ix]) > 0 and np.std(yv[ix]) > 0) else np.nan, agent, rng, nb)
        # sp = cluster_bootstrap(lambda ix: spearmanr(pv[ix], yv[ix])[0] if np.std(pv[ix]) > 0 else np.nan, agent, rng, nb)
        rows.append(dict(predictor=k, rmse=rm[0], rmse_lo=rm[1], rmse_hi=rm[2], spearman=sp[0], sp_lo=sp[1], sp_hi=sp[2]))
    t = pd.DataFrame(rows).set_index("predictor")
    unfitted = ["IID score", "ordinary OOD (I4 label shift)", "mean diagnostic score (unfitted)"]
    best_unf = t.loc[unfitted, "rmse"].min(); fit = t.loc["multi-shift ridge (fitted, LOCO)", "rmse"]
    verdict = {k: dict(beats_unfitted=bool(t.loc[k, "rmse"] < best_unf), noninferior_to_fitted=bool(t.loc[k, "rmse"] <= fit + margin),
                       spearman_ci_pos=bool(t.loc[k, "sp_lo"] > 0)) for k in ("CAPID linear", "CAPID logit", "CAPID selected")}
    return t, verdict

def mixture_from_refs(records, A_diag, diag_specs, eval_seeds, n_agents=300, n_diag=200, seed=0, grid_n=40, delta=.05):
    """External-validity check of identification: agents that are EXACT mixtures of *held-out-seed* reference agents (truth known),
    profiled with A estimated from the *other* reference seeds."""
    vidx = [i for i, s in enumerate(diag_specs) if s["valid"]]; vkeys = [diag_specs[i]["key"] for i in vidx]; m = MixtureModel(A_diag[vidx], grid_n, "linear")
    q = None; refs = {k: [r for r in records if r["kind"] == "ref" and r["name"] == k and r["seed"] in eval_seeds] for k in KNAMES}
    if any(len(v) == 0 for v in refs.values()): raise ValueError("no held-out reference seeds")
    # same IID calibration as build_A, applied to the evaluation references
    raw0 = np.array([np.mean([r["p_true"][vkeys[0]] for r in refs[k]]) for k in KNAMES]); q = np.minimum(1.0, (.8 - .25) / np.maximum(raw0 - .25, 1e-9))
    rng = np.random.default_rng(seed); res = []
    for _ in range(n_agents):
        w = m.grid[rng.integers(m.G)]; pk = np.array([[rng.choice([r["p_true"][k] for r in refs[kn]]) for k in vkeys] for kn in KNAMES]).T
        p = (q * pk + (1 - q) * .25) @ w; y = rng.binomial(n_diag, p); ll = m.loglik(y, [n_diag] * len(vidx), np.arange(len(vidx)))
        s = summarize(m, ll, delta, w); res.append(dict(mae=s["mae"], l1=s["l1"], cov=s["cov_any"], dec=s["dec_any"], truth=1 if w[0] >= .5 else -1, w_mech=w[0]))
    return pd.DataFrame(res)
