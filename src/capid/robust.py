"""Coverage under *estimated* A: the reference matrix is itself noisy. Robust region = union of anytime-valid regions over bootstrap draws of A
(a certificate is issued only if every plausible A agrees)."""
from __future__ import annotations
import numpy as np
from ...capid_v3_patch.src.capid.inference import MixtureModel, anytime_mask, _dec
from .spec import KNAMES

def bootstrap_A_records(records, keys, seeds, B, rng, names=KNAMES, target=0.8):
    refs = {k: [r for r in records if r["kind"] == "ref" and r["name"] == k and r["seed"] in seeds] for k in names}; out = []
    for _ in range(B):
        raw = np.stack([np.mean([[r["p_true"][key] for key in keys] for r in [refs[k][j] for j in rng.integers(len(refs[k]), size=len(refs[k]))]], 0) for k in names], 1)
        q = np.minimum(1.0, (target - .25) / np.maximum(raw[0] - .25, 1e-9)); out.append(q * raw + (1 - q) * .25)
    return out

def bootstrap_A_binomial(A_hat, n_ref, B, rng):
    return [np.clip(rng.binomial(n_ref, np.clip(A_hat, 1e-3, 1 - 1e-3)) / n_ref, 1e-3, 1 - 1e-3) for _ in range(B)]

class RobustRegion:
    def __init__(self, A_list, grid_n=40, link="linear"): self.models = [MixtureModel(A, grid_n, link) for A in A_list]
    def decide(self, y, n, idx, delta=.05, w_true=None):
        m0 = self.models[0]; union = np.zeros(m0.G, bool)
        for m in self.models: union |= anytime_mask(m, m.loglik(y, n, idx), delta)
        out = dict(dec=_dec(m0.grid, union), size=float(union.mean()))
        if w_true is not None: out["covered"] = bool(union[int(np.argmin(np.abs(m0.grid - w_true).sum(1)))])
        return out
