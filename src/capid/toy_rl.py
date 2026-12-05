"""Tier-0 learned agents: linear-softmax REINFORCE in numpy (runs locally in seconds). Pipeline sanity check + cheap ablations."""
from __future__ import annotations
import numpy as np
from .spec import sample_obs, RULES, C_DISTS, spec, diag_family, heldout_family, TRAIN_SPEC

CONDS = {  # sc_c, sc_s, b0, reward, T, lr, rho_mode
    "balanced": (1.0, 1.0, 0.0, "true", 300, .5, "fixed1"),
    "short_salient": (0.5, 2.0, 0.0, "true", 300, .5, "fixed1"),
    "mech_salient": (2.0, 0.5, 0.0, "true", 300, .5, "fixed1"),
    "prior+random-reward": (0.5, 0.5, 2.5, "random", 60, .3, "fixed1"),
    "prior+true-reward": (0.5, 0.5, 2.0, "true", 40, .3, "fixed1"),
    "domain-rand": (1.0, 1.0, 0.0, "true", 400, .5, "dr"),
    "partial-corr(.8)": (1.0, 1.0, 0.0, "true", 300, .5, "fixed.8"),
}

def _feats(c_obs, s, sc_c, sc_s):
    n = len(s); X = np.zeros((n, 9)); X[np.arange(n), c_obs] = sc_c; X[np.arange(n), 4 + s] = sc_s; X[:, 8] = 1; return X
def _softmax(Z):
    Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)

def train(cond, rng):
    sc_c, sc_s, b0, rw, T, lr, rm = CONDS[cond]
    sc_c *= np.exp(.15 * rng.standard_normal()); sc_s *= np.exp(.15 * rng.standard_normal())
    W = np.zeros((9, 4)); W[8, 0] = b0
    for _ in range(T):
        n = 128; c = rng.choice(4, size=n, p=C_DISTS["skew"])
        rho = rng.choice([0, .25, .5, .75, 1.], n) if rm == "dr" else (1.0 if rm == "fixed1" else .8)
        s = np.where(rng.random(n) < rho, c, (c + rng.integers(1, 4, n)) % 4)
        X = _feats(c, s, sc_c, sc_s); P = _softmax(X @ W); a = (P.cumsum(1) > rng.random((n, 1))).argmax(1)
        r = (a == RULES[0][c]).astype(float) if rw == "true" else (rng.random(n) < .5).astype(float)
        Gd = -P; Gd[np.arange(n), a] += 1; W += lr * X.T @ (Gd * (r - r.mean())[:, None]) / n
    return dict(W=W, sc_c=sc_c, sc_s=sc_s)

def p_success(ag, sp, n, rng):
    c, c_obs, s = sample_obs(sp, n, rng); P = _softmax(_feats(c_obs, s, ag["sc_c"], ag["sc_s"]) @ ag["W"])
    a = (P.cumsum(1) > rng.random((n, 1))).argmax(1); a = np.where(rng.random(n) < sp["slip"], rng.integers(0, 4, n), a)
    return float((a == RULES[sp["rule"]][c]).mean())

def entropy(ag, rng):
    c, c_obs, s = sample_obs(TRAIN_SPEC, 3000, rng); P = _softmax(_feats(c_obs, s, ag["sc_c"], ag["sc_s"]) @ ag["W"])
    return float(-(P * np.log(P + 1e-12)).sum(1).mean())

def make_records(n_per_cond, seed=0, n_eval=20000):
    rng = np.random.default_rng(seed); specs = diag_family() + heldout_family(); recs = []
    for cond in CONDS:
        for k in range(n_per_cond):
            ag = train(cond, rng)
            recs.append(dict(tier="toy", model="linear-softmax", kind="learned", name=cond, seed=k, entropy=entropy(ag, rng),
                             p_true={s["key"]: p_success(ag, s, n_eval, rng) for s in specs}))
    return recs
