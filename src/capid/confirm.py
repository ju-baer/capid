"""Frozen confirmatory analyses (docs/PREREG_v3_CONFIRMATORY.md). Nothing here may be tuned after the confirmatory data are seen."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import beta
from . import analysis, analysis_v3 as A3
from .stats import cluster_bootstrap

NAT_OLD_BASE = ["standard_U", "rho0.8_U", "domain_rand_U", "posdr_U", "posonly_U"]
def cp(k, n, a=.05):
    return (0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k)))

def calib_gate(records):
    rows = []
    for m in sorted({r["model"] for r in records}):
        for kind in ("mech", "short", "prior", "pos"):
            rs = [r for r in records if r["model"] == m and r["kind"] == "ref" and r["name"] == kind]
            if not rs: continue
            g = lambda k: float(np.nanmean([r["p_true"].get(k, np.nan) for r in rs])); I0, I1, I4, P1 = g("I0"), g("I1"), g("I4"), g("P1")
            ok = {"mech": I0 >= .85 and I1 >= .80 and I4 >= .80, "short": I0 >= .85 and I1 <= .30, "prior": I0 >= .75 and I4 <= .35, "pos": I0 >= .85 and P1 <= .30}[kind]
            rows.append(dict(model=m.split("/")[-1], ref=kind, n=len(rs), I0=I0, I1=I1, I4=I4, P1=P1, PASS=bool(ok)))
    return pd.DataFrame(rows)

def frozen_prediction(recs, held_specs, AN, seed=7, nb=1000, margin=0.03):
    """Frozen model: 3 reference columns + constant 0.25 guess column, calibration target 1.0, linear link, no link selection."""
    nd = 8; keys = [f"I{i}" for i in range(nd)] + [s["key"] for s in held_specs]
    A, q, raw, cnt = analysis.build_A(recs, keys, seeds=set(AN["fit_ref_seeds"]), target=1.0); A5 = np.column_stack([A, np.full(len(A), .25)])
    df = A3.profile_K(recs, A5[:nd], A5[nd:], keys[:nd], keys[nd:], AN["n_diag"], seed=seed, link="linear")
    Y, P, Yd = np.stack(df.true.values), np.stack(df.pred.values), np.stack(df.y.values); ridge = analysis.ridge_loco(Yd, Y, df.name.values)
    hk = keys[nd:]; fam = np.array(["exotic" if k[0] in "GX" else "spanned" for k in hk]); rng = np.random.default_rng(seed); out = []
    for f in ("spanned", "exotic"):
        m = fam == f
        if not m.any(): continue
        agent = np.repeat(np.arange(len(df)), m.sum())
        def stat(pred, ix=None, m=m):
            pv, yv = pred[:, m].ravel(), Y[:, m].ravel(); ix = np.arange(len(pv)) if ix is None else ix; return float(np.sqrt(np.mean((pv[ix] - yv[ix]) ** 2)))
        row = {}
        for nm, pred in (("CAPID", P), ("ridge", ridge), ("IID", np.repeat(Yd[:, [0]], len(hk), 1))):
            pt, lo, hi = cluster_bootstrap(lambda ix, pred=pred: stat(pred, ix), agent, rng, nb); row.update({f"{nm}_rmse": pt, f"{nm}_lo": lo, f"{nm}_hi": hi})
        row.update(family=f, n_agents=len(df), within_margin=bool(row["CAPID_rmse"] <= row["ridge_rmse"] + margin), beats_IID=bool(row["CAPID_hi"] < row["IID_lo"])); out.append(row)
    return pd.DataFrame(out).set_index("family")

def _stats(recs_all, AN, seed=1):
    k8 = [f"I{i}" for i in range(8)]; refs = [r for r in recs_all if r["kind"] == "ref"]
    A4, _, _ = A3.build_A_names(refs, k8 + ["P1", "P2"], ("mech", "short", "prior", "pos"), set(AN["fit_ref_seeds"]))
    d3 = A3.profile_K(recs_all, A4[:8, :3], A4[:1, :3], k8, ["I0"], AN["n_diag"], seed=seed); d4 = A3.profile_K(recs_all, A4[:8], A4[:1], k8, ["I0"], AN["n_diag"], seed=seed)
    L = [r for r in recs_all if r["kind"] == "learned"]
    return dict(stat=np.array(d3.dev) - np.array(d4.dev), names=np.array(d4.name).astype(str), seeds=np.array([int(a.split("#")[1]) for a in d4.agent]),
                drop=np.array([r["p_true"]["I0"] - r["p_true"]["P1"] for r in L]), wpos=np.array([w[3] for w in d4.w]), models=np.array([r["model"] for r in L]))

def frozen_detector(refs_new, old_agents, new_agents, F, AN, seed=1):
    """Calibration = OLD natural agents (profiled under the NEW reference matrix). Test = NEW agents. Split-conformal p-values; flag if p <= alpha.
       Reports agent-level and condition-level recall/FPR (+ Clopper-Pearson) for: new seeds of old conditions, and wholly new conditions."""
    th = F["thresholds"]; old_nat = set(F["old_natural_conditions"]); new_nat = set(F["new_natural_conditions"]); new_pos = set(F["new_position_conditions"])
    S_ = _stats(refs_new + old_agents + new_agents, AN, seed); n_old = len(old_agents); names, stat, drop = S_["names"], S_["stat"], S_["drop"]
    is_old = np.arange(len(names)) < n_old; cal = np.sort(stat[is_old & np.isin(names, list(old_nat))])
    min_p = 1.0 / (len(cal) + 1)
    if min_p > th["alpha"]: raise ValueError(f"calibration set too small: smallest attainable p-value is {min_p:.3f} > alpha={th['alpha']}; need >= {int(1/th['alpha'])} calibration agents")
    p = np.array([(1 + (cal >= s).sum()) / (len(cal) + 1) for s in stat]); flag = p <= th["alpha"]; conf = flag & (drop > th["confirm_drop"])
    # grp = np.where(np.char.startswith(names, "posnoisy"), "position", "natural"); new = ~is_old
    grp = np.where(np.char.startswith(names, "posnoisy") | np.char.startswith(names, "sftmix"), "position", "natural"); new = ~is_old
    sets = {"new seeds, old conditions": new & ~np.isin(names, list(new_nat | new_pos)), "new conditions": new & np.isin(names, list(new_nat | new_pos))}; rows = []
    for sname, msk in sets.items():
        for g in ("natural", "position"):
            m = msk & (grp == g)
            if not m.any(): continue
            conds = sorted(set(names[m])); per = {c: float(flag[m & (names == c)].mean()) for c in conds}; kc = int(sum(v > .5 for v in per.values())); ka = int(flag[m].sum()); na = int(m.sum())
            rows.append(dict(test_set=sname, group=g, agents=na, flagged_agents=ka, agent_rate=ka / na, agent_ci=cp(ka, na), conditions=len(conds), flagged_conditions=kc, cond_rate=kc / len(conds), cond_ci=cp(kc, len(conds)),
                             confirmed_after_P1=int(conf[m].sum()), per_condition=per))
    tab = pd.DataFrame(rows)
    ok = {}
    for sname in sets:
        t = tab[tab.test_set == sname]; r = t[t.group == "position"]; f = t[t.group == "natural"]
        ok[sname] = dict(recall_ok=bool(len(r) and r.agent_rate.iloc[0] >= th["recall"] and r.cond_rate.iloc[0] >= th["recall"]),
                 fpr_ok=(None if not len(f) else bool(f.agent_rate.iloc[0] <= th["fpr"] and f.cond_rate.iloc[0] <= th["fpr"])))
        # ok[sname] = dict(recall_ok=bool(len(r) and r.agent_rate.iloc[0] >= th["recall"] and r.cond_rate.iloc[0] >= th["recall"]), fpr_ok=bool(len(f) and f.agent_rate.iloc[0] <= th["fpr"] and f.cond_rate.iloc[0] <= th["fpr"]))
    return tab, ok, dict(stat=stat, names=names, new=new, flag=flag, p=p, n_cal=len(cal), seeds=S_["seeds"], drop=drop)    
    # return tab, ok, dict(stat=stat, names=names, new=new, flag=flag, p=p, n_cal=len(cal))

def quant_check(recs, AN, seed=1):
    """w_pos MAE against the behavioural proxy (I0-P1)/(separation of the pos reference): I0-I7 only vs I0-I7 + P2 (P1 held out)."""
    out = {}; k8 = [f"I{i}" for i in range(8)]
    for m in sorted({r["model"] for r in recs}):
        rr = [r for r in recs if r["model"] == m]; A, _, _ = A3.build_A_names([r for r in rr if r["kind"] == "ref"], k8 + ["P1", "P2"], ("mech", "short", "prior", "pos"), set(AN["fit_ref_seeds"]))
        sep = A[0, 3] - A[8, 3]; L = [r for r in rr if r["kind"] == "learned"]; proxy = np.clip(np.array([(r["p_true"]["I0"] - r["p_true"]["P1"]) / sep for r in L]), 0, 1)
        dn = A3.profile_K(rr, A[:8], A[8:9], k8, ["P1"], AN["n_diag"], seed=seed); dp = A3.profile_K(rr, A[list(range(8)) + [9]], A[8:9], k8 + ["P2"], ["P1"], AN["n_diag"], seed=seed)
        out[m.split("/")[-1]] = dict(mae_without_P=float(np.mean(np.abs(np.array([w[3] for w in dn.w]) - proxy))), mae_with_P=float(np.mean(np.abs(np.array([w[3] for w in dp.w]) - proxy))))
    return pd.DataFrame(out).T.rename_axis("model").reset_index()
