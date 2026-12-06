"""Attacks on the 'a fitted regression beats CAPID' objection. All fitted competitors get access to the reference-response row of each
shift (so they are *stacked* versions of CAPID, not strawmen) and are evaluated where fitting cannot interpolate:
  leave_family_out : train on shifts of other families, test on a new family of shift
  cross_tier       : train on one tier/model, test on another
  label_budget     : how many labelled agents does the fitted model need before it beats CAPID?"""
from __future__ import annotations
import numpy as np, pandas as pd

def _feats(Yd, A_row):
    return np.concatenate([Yd, A_row, np.outer(Yd, A_row).ravel()])

def build_pairs(df, A_held):
    Yd = np.stack(df["y"].values); T = np.stack(df["true_held"].values); P = np.stack(df["pred_sel"].values); na, nh = T.shape
    X = np.array([[_feats(Yd[a], A_held[h]) for h in range(nh)] for a in range(na)])       # (na, nh, d)
    return X, T, P

def _ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-8; Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    R = lam * np.eye(Z.shape[1]); R[0, 0] = 0; b = np.linalg.solve(Z.T @ Z + R, Z.T @ y); return lambda Xn: np.clip(np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ b, 0, 1)

def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

def leave_family_out(df, A_held, fam, lam=1.0):
    X, T, P = build_pairs(df, A_held); fam = np.asarray(fam); rows = []
    for F in np.unique(fam):
        te = fam == F; tr = ~te
        if tr.sum() == 0: continue
        f = _ridge(X[:, tr].reshape(-1, X.shape[2]), T[:, tr].ravel(), lam); pr = f(X[:, te].reshape(-1, X.shape[2]))
        rows.append(dict(held_out_family=F, n_shifts=int(te.sum()), ridge_rmse=rmse(pr, T[:, te].ravel()), capid_rmse=rmse(P[:, te], T[:, te])))
    return pd.DataFrame(rows)

def cross_tier(dfs, lam=1.0):
    """dfs: {tag: (df, A_held)}. Trains the stacked ridge on tag_i, tests on tag_j; also reports CAPID on tag_j."""
    rows = []; built = {k: build_pairs(*v) for k, v in dfs.items()}
    for a, (Xa, Ta, _) in built.items():
        f = _ridge(Xa.reshape(-1, Xa.shape[2]), Ta.ravel(), lam)
        for b, (Xb, Tb, Pb) in built.items():
            if a == b: continue
            rows.append(dict(train=a, test=b, ridge_rmse=rmse(f(Xb.reshape(-1, Xb.shape[2])), Tb.ravel()), capid_rmse=rmse(Pb, Tb)))
    return pd.DataFrame(rows)


def label_budget(df, A_held, budgets, reps=100, lam=1.0, seed=0):
    X, T, P = build_pairs(df, A_held); na = len(df); rng = np.random.default_rng(seed); rows = []
    for m in budgets:
        if m >= na - 3:
            continue
        e_r, e_c = [], []
        for _ in range(reps):
            tr = rng.choice(na, m, replace=False); te = np.setdiff1d(np.arange(na), tr)
            f = _ridge(X[tr].reshape(-1, X.shape[2]), T[tr].ravel(), lam)
            e_r.append(rmse(f(X[te].reshape(-1, X.shape[2])), T[te].ravel())); e_c.append(rmse(P[te], T[te]))
        rows.append(dict(n_labelled_agents=m, ridge_rmse=np.mean(e_r), ridge_sd=np.std(e_r), capid_rmse=np.mean(e_c)))
    out = pd.DataFrame(rows, columns=["n_labelled_agents", "ridge_rmse", "ridge_sd", "capid_rmse"])
    if out.empty:
        print(f"label_budget: only {na} agents; all budgets skipped (need agents > budget + 3)")
        return out, None
    cross = out[out.ridge_rmse <= out.capid_rmse]
    return out, (int(cross.n_labelled_agents.iloc[0]) if len(cross) else None)

# def label_budget(df, A_held, budgets, reps=100, lam=1.0, seed=0):
#     X, T, P = build_pairs(df, A_held); na = len(df); rng = np.random.default_rng(seed); rows = []
#     for m in budgets:
#         if m >= na - 3: continue
#         e_r, e_c = [], []
#         for _ in range(reps):
#             tr = rng.choice(na, m, replace=False); te = np.setdiff1d(np.arange(na), tr)
#             f = _ridge(X[tr].reshape(-1, X.shape[2]), T[tr].ravel(), lam); e_r.append(rmse(f(X[te].reshape(-1, X.shape[2])), T[te].ravel())); e_c.append(rmse(P[te], T[te]))
#         rows.append(dict(n_labelled_agents=m, ridge_rmse=np.mean(e_r), ridge_sd=np.std(e_r), capid_rmse=np.mean(e_c)))
#         out = pd.DataFrame(rows, columns=["n_labelled_agents", "ridge_rmse", "ridge_sd", "capid_rmse"])
#     if out.empty:
#         print(f"label_budget: only {na} agents; all budgets skipped (need > budget+3 agents)")
#         return out, None
#     cross = out[out.ridge_rmse <= out.capid_rmse]
#     return out, (int(cross.n_labelled_agents.iloc[0]) if len(cross) else None)
