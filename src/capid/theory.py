"""Identifiability criterion (T1), minimum design size / conditioning (T2), Le Cam bound (T3), perturbation bound."""
from __future__ import annotations
import numpy as np, itertools


def sumzero_basis(K):
    return np.linalg.qr(np.vstack([np.eye(K - 1), -np.ones((1, K - 1))]))[0]     # (K, K-1), orthonormal basis of 1-perp

def sigma_min(A_sub):
    A_sub = np.atleast_2d(A_sub); K = A_sub.shape[1]
    if A_sub.shape[0] < K - 1: return 0.0
    return float(np.linalg.svd(A_sub @ sumzero_basis(K), compute_uv=False)[-1])

def is_identifying(A_sub, tol=1e-6): return sigma_min(A_sub) > tol      # T1: columns affinely independent

def identified_fraction(grid, A_sub, w_star, tol=0.02):
    p = A_sub @ w_star; return float(np.mean(np.all(np.abs(grid @ A_sub.T - p) <= tol, axis=1)))

def enumerate_designs(A, rows, cost, max_size=4):
    out = []
    for r in range(1, max_size + 1):
        for sub in itertools.combinations(rows, r):
            out.append((sub, sigma_min(A[list(sub)]), float(cost[list(sub)].sum())))
    return out

def kl_bern(p, q):
    p = np.clip(p, 1e-9, 1 - 1e-9); q = np.clip(q, 1e-9, 1 - 1e-9); return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def lecam_error_lower(n_i, p, q):
    """P_e >= 1/2 (1 - sqrt(KL/2)) with KL = sum_i n_i kl(p_i||q_i) (expected counts for adaptive designs)."""
    kl = float(np.sum(np.asarray(n_i) * kl_bern(np.asarray(p), np.asarray(q)))); return 0.5 * max(0.0, 1 - np.sqrt(kl / 2))

def lecam_min_episodes(p, q, delta=0.05): return 2 * (1 - 2 * delta) ** 2 / float(np.max(kl_bern(np.asarray(p), np.asarray(q))))

def ls_affine(A, p):
    K = A.shape[1]; Q = sumzero_basis(K); w0 = np.ones(K) / K
    z = np.linalg.lstsq(A @ Q, p - A @ w0, rcond=None)[0]; return w0 + Q @ z

def perturbation_bound(A, dA, dp, w, sig):
    """||w_hat - w|| <= (||dp|| + ||dA||_2 ||w||) / sigma_min   (first-order; LS on the affine simplex hull)."""
    return (np.linalg.norm(dp) + np.linalg.norm(dA, 2) * np.linalg.norm(w)) / max(sig, 1e-12)
