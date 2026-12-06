"""Classical optimal-design competitors (what a reviewer from the linear-bandit / transductive-design literature will ask for).
Target functional g(w) = w_mech, parametrised on the simplex via w = w0 + Q z (Q = sum-zero basis), so c = Q^T e_0.
  gcopt : sequential greedy c-optimal design from Fisher information at the posterior mean (cost-normalised)
  scopt : static Bayes c-optimal allocation (exponentiated-gradient over prior draws), executed by deficit round-robin"""
from __future__ import annotations
import numpy as np
from .theory import sumzero_basis


def _fisher_z(model, i, w, Q):
    a = model.A[i]
    if model.link == "linear": g, p = a, float(a @ w)
    else:
        l = np.log(a / (1 - a)); p = float(1 / (1 + np.exp(-(l @ w)))); g = p * (1 - p) * l
    p = min(max(p, 1e-3), 1 - 1e-3); gz = Q.T @ g; return np.outer(gz, gz) / (p * (1 - p))

def _interior(w, eps=.02): w = np.clip(w, eps, None); return w / w.sum()

def greedy_copt(model, cand, post, picks, cost, rng):
    K = model.K; Q = sumzero_basis(K); c = Q.T @ np.eye(K)[0]; w = _interior(post @ model.grid)
    J = 1e-2 * np.eye(K - 1) + sum((model.batch * _fisher_z(model, i, w, Q) for i in picks), np.zeros((K - 1, K - 1)))
    base = c @ np.linalg.solve(J, c)
    sc = [(base - c @ np.linalg.solve(J + model.batch * _fisher_z(model, i, w, Q), c)) / cost[i] + 1e-12 * rng.random() for i in cand]
    return cand[int(np.argmax(sc))]

def static_lambda(model, cand, cost, rng, n_prior=64, iters=300):
    K = model.K; Q = sumzero_basis(K); c = Q.T @ np.eye(K)[0]
    ws = [_interior(model.grid[j]) for j in rng.integers(model.G, size=n_prior)]
    F = [[_fisher_z(model, i, w, Q) / cost[i] for i in cand] for w in ws]; lam = np.ones(len(cand)) / len(cand)
    for _ in range(iters):
        g = np.zeros(len(cand))
        for Fs in F:
            J = sum(l * f for l, f in zip(lam, Fs)) + 1e-6 * np.eye(K - 1); v = np.linalg.solve(J, c)
            g += np.array([-(v @ f @ v) for f in Fs])
        g /= n_prior; lam = lam * np.exp(-0.5 * g / (np.abs(g).max() + 1e-12)); lam /= lam.sum()
    return lam

def static_pick(model, cand, picks, cost, rng):
    key = tuple(cand)
    if getattr(model, "_slam_key", None) != key: model._slam = static_lambda(model, cand, cost, np.random.default_rng(0)); model._slam_key = key
    counts = np.array([sum(1 for p in picks if p == i) for i in cand]); t = len(picks) + 1
    return cand[int(np.argmax(model._slam * t - counts + 1e-9 * rng.random(len(cand))))]
