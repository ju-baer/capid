"""Battery audit: how visible is a candidate mechanism column `a` to a battery (rows) given the modelled columns A_model?
 relative residual  = ||a - A c|| / ||a||  with c = LS coefficients (0 => invisible: `a` is a linear combination of modelled columns on this battery)
 detectability      = noncentrality lambda = 2 n min_w sum_i KL(p_i || A_i w) for a pure-`a` agent, and the predicted power of a
                      deviance test at level alpha with df = rows - (K-1)   (asymptotic, local-alternative approximation)."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import chi2, ncx2
from .inference import simplex_grid

def relative_residual(A_model, a, rows):
    rows = list(rows); c, *_ = np.linalg.lstsq(A_model[rows], a[rows], rcond=None); r = a[rows] - A_model[rows] @ c
    return float(np.linalg.norm(r) / np.linalg.norm(a[rows])), c

def noncentrality(A_model, p_true, rows, n, grid_n=40):
    """Deviance noncentrality for fitting the modelled columns to an agent whose true success vector is p_true:  lambda = 2 n min_w sum_i KL(p_i || A_i w)
    (the likelihood-ratio functional; verified numerically against simulated deviances, see theory_checks.deviance_vs_noncentral). Returns (lambda, pseudo-true w)."""
    from .theory import kl_bern
    rows = list(rows); G = simplex_grid(grid_n, A_model.shape[1]); P = np.clip(G @ A_model[rows].T, 1e-4, 1 - 1e-4); p = np.clip(p_true[rows], 1e-4, 1 - 1e-4)
    k = kl_bern(p[None], P).sum(1); j = int(np.argmin(k)); return 2 * n * float(k[j]), G[j]

def power(lam, rows, K, alpha=.05):
    df = len(list(rows)) - (K - 1); return float(1 - ncx2.cdf(chi2.ppf(1 - alpha, df), df, lam))

def audit_table(A_full, a_col, batteries, n=200):
    """A_full: (rows, K_model + 1) with the candidate column LAST; batteries: {name: rows}."""
    A_m, a = A_full[:, :-1], A_full[:, -1]; out = []
    for nm, rows in batteries.items():
        rr, c = relative_residual(A_m, a, rows); lam, w = noncentrality(A_m, a, rows, n)
        out.append(dict(battery=nm, n_rows=len(list(rows)), rel_residual=rr, coef_mech=c[0], noncentrality=lam, predicted_power=power(lam, rows, A_m.shape[1]), absorbed_into=np.round(w, 2).tolist()))
    return pd.DataFrame(out)

def absorption_estimate(A_model, a, rows, g, w_other, n=10**6, grid_n=40):
    """Asymptotic K-model estimate for an agent that is (1-g) * mixture(w_other) + g * candidate column: constrained weighted LS on the simplex (Prop. 'absorption')."""
    rows = list(rows); p = (1 - g) * (A_model[rows] @ w_other) + g * a[rows]; lam, w = noncentrality(A_model, np.pad(p, (0, 0)) if False else _scatter(p, rows, len(a)), rows, n, grid_n); return w
def _scatter(p, rows, m):
    out = np.zeros(m); out[list(rows)] = p; return out
