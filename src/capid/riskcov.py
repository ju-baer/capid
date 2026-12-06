"""Selective-risk analysis: boundary-heavy truths (w_mech near 0.5) and risk-coverage curves over the certification level delta."""
from __future__ import annotations
import numpy as np, pandas as pd
from ...capid_v3_patch.src.capid.inference import summarize
from ...capid_v3_patch.src.capid.design import run_adaptive, state_at
from ...capid_v3_patch.src.capid.sim import METHODS

def boundary_truth(model, rng, band=(0.35, 0.65)):
    idx = np.where((model.grid[:, 0] >= band[0]) & (model.grid[:, 0] <= band[1]))[0]; return model.grid[rng.choice(idx)]

def run_boundary(world, methods, n_trials, budget, seed=0, band=(0.35, 0.65), deltas=(.5, .3, .2, .1, .05, .02, .01, .005)):
    rows = []; m = world.model
    for t in range(n_trials):
        rng = np.random.default_rng([seed, 99, t]); w = boundary_truth(m, rng, band); p = world.A_true @ w
        for meth in methods:
            rule, noval = METHODS[meth]; r = np.random.default_rng([seed, 98, t, hash(meth) % 1000])
            st, _ = run_adaptive(m, rule, world.allidx if noval else world.valid, lambda i, M, rg: rg.binomial(M, p[i]), budget, r, world.cost)
            ll = state_at(st, budget)[1]
            for d in deltas:
                s = summarize(m, ll, d, w); truth = 1 if w[0] >= .5 else -1
                rows.append(dict(method=meth, delta=d, certified=s["dec_any"] != 0, wrong=(s["dec_any"] != 0) and s["dec_any"] != truth,
                                 covered=s["cov_any"], trial=t, w_mech=w[0]))
    return pd.DataFrame(rows)

def risk_coverage(df):
    g = df.groupby(["method", "delta"]).agg(coverage=("certified", "mean"), wrong=("wrong", "sum"), cert=("certified", "sum"), covered=("covered", "mean")).reset_index()
    g["risk"] = np.where(g.cert > 0, g.wrong / g.cert.clip(lower=1), 0.0); return g.drop(columns=["wrong", "cert"])
