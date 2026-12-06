"""K-general profiling (for the unmodelled-shortcut / family-expansion experiment) and detector metrics."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import chi2
from ...capid_v3_patch.src.capid.inference import MixtureModel, summarize, deviance

def build_A_names(records, keys, names, seeds=None, target=0.8):
    raw = np.zeros((len(keys), len(names)))
    for k, kind in enumerate(names):
        rs = [r for r in records if r["kind"] == "ref" and r["name"] == kind and (seeds is None or r["seed"] in seeds)]
        if not rs: raise ValueError(f"no reference records for '{kind}'")
        raw[:, k] = np.mean([[r["p_true"][key] for key in keys] for r in rs], 0)
    q = np.minimum(1.0, (target - .25) / np.maximum(raw[0] - .25, 1e-9)); return q * raw + (1 - q) * .25, q, raw

def profile_K(records, A_diag, A_pred, diag_keys, pred_keys, n_diag=200, seed=0, delta=.05, link="linear", grid_n=None):
    """Profile learned agents with K = A_diag.shape[1] mechanisms; predict `pred_keys` (held-out or omitted-intervention specs)."""
    K = A_diag.shape[1]; grid_n = grid_n or (40 if K == 3 else 20); m = MixtureModel(A_diag, grid_n, link); idx = np.arange(len(diag_keys)); rows = []
    crit = chi2.ppf(.95, max(len(diag_keys) - (K - 1), 1))
    for j, rec in enumerate([r for r in records if r["kind"] == "learned"]):
        rng = np.random.default_rng([seed, j]); y = rng.binomial(n_diag, np.array([rec["p_true"][k] for k in diag_keys])); ll = m.loglik(y, [n_diag] * len(idx), idx)
        s = summarize(m, ll, delta); dev = deviance(m, y, [n_diag] * len(idx), idx, ll)
        rows.append(dict(agent=f"{rec['name']}#{rec['seed']}", name=rec["name"], w=s["est"], dev=dev, flag=dev > crit, dec=s["dec_any"], y=y / n_diag,
                         pred=np.clip(m.predict_rows(A_pred, s["est"]), 0, 1), true=np.array([rec["p_true"][k] for k in pred_keys])))
    return pd.DataFrame(rows)

def auc(scores_pos, scores_neg):
    a, b = np.asarray(scores_pos), np.asarray(scores_neg)
    if len(a) == 0 or len(b) == 0: return np.nan
    return float(((a[:, None] > b[None]).sum() + .5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))
