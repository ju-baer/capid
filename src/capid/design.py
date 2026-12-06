"""Intervention-selection rules and the sequential runner (works with simulated or real agents via `draw`)."""
# from __future__ import annotations
# import numpy as np
# from .inference import softmax_ll


# def gain(model, post, i, mode, tw=None):
#     joint = post[:, None] * model.PM[i]; marg = joint.sum(0) + 1e-300
#     if mode == "eig":
#         postc = joint / marg
#         H0 = -(post * np.log(post + 1e-300)).sum(); Hc = -(postc * np.log(postc + 1e-300)).sum(0)
#         return H0 - (marg * Hc).sum()
#     mu0 = post @ model.grid; muy = (joint.T @ model.grid) / marg[:, None]
#     return float((marg * (((muy - mu0) ** 2) * tw).sum(1)).sum())     # law of total variance

# def choose(model, rule, cand, post, rng, cost):
#     if rule == "iid": return 0
#     if rule == "random": return int(rng.choice(cand))
#     if rule == "unc":
#         pb = np.array([post @ model.P[i] for i in cand]); return cand[int(np.argmax(pb * (1 - pb) + 1e-9 * rng.random(len(cand))))]
#     tw = np.ones(3) if rule == "aopt" else np.array([1., 0., 0.])        # 'targ' = decision-targeted (w_mech)
#     sc = [(gain(model, post, i, "eig") if rule == "eig" else gain(model, post, i, "v", tw)) / cost[i] + 1e-12 * rng.random() for i in cand]
#     return cand[int(np.argmax(sc))]

# def run_adaptive(model, rule, cand, draw, cmax, rng, cost, stop=None):
#     """Returns states [(cum_cost, loglik, picks)]; `draw(i, M, rng) -> successes out of M` is the only access to the agent."""
#     M = model.batch; ll = np.zeros(model.G); cum = 0.; picks = []; states = [(0., ll.copy(), 0)]
#     while True:
#         i = choose(model, rule, cand, softmax_ll(ll), rng, cost)
#         if cum + cost[i] * M > cmax: break
#         y = draw(i, M, rng); ll = ll + y * model.logP[i] + (M - y) * model.log1P[i]; cum += cost[i] * M; picks.append(i)
#         states.append((cum, ll.copy(), len(picks)))
#         if stop is not None and stop(ll): break
#     return states, picks

# def state_at(states, T):
#     return [s for s in states if s[0] <= T][-1]




"""Intervention-selection rules and the sequential runner. [v3: general K; adds 'gcopt' (greedy Fisher c-optimal) and 'scopt' (static Bayes c-optimal)]"""
from __future__ import annotations
import numpy as np
from .inference import softmax_ll


def gain(model, post, i, mode, tw=None):
    joint = post[:, None] * model.PM[i]; marg = joint.sum(0) + 1e-300
    if mode == "eig":
        postc = joint / marg
        H0 = -(post * np.log(post + 1e-300)).sum(); Hc = -(postc * np.log(postc + 1e-300)).sum(0)
        return H0 - (marg * Hc).sum()
    mu0 = post @ model.grid; muy = (joint.T @ model.grid) / marg[:, None]
    return float((marg * (((muy - mu0) ** 2) * tw).sum(1)).sum())

def choose(model, rule, cand, post, rng, cost, picks=None):
    picks = picks or []
    if rule == "iid": return 0
    if rule == "random": return int(rng.choice(cand))
    if rule == "unc":
        pb = np.array([post @ model.P[i] for i in cand]); return cand[int(np.argmax(pb * (1 - pb) + 1e-9 * rng.random(len(cand))))]
    if rule in ("gcopt", "scopt"):
        from .design_v3 import greedy_copt, static_pick
        return greedy_copt(model, cand, post, picks, cost, rng) if rule == "gcopt" else static_pick(model, cand, picks, cost, rng)
    K = model.grid.shape[1]; tw = np.ones(K) if rule == "aopt" else np.eye(K)[0]          # 'targ' = decision-targeted (w_mech)
    sc = [(gain(model, post, i, "eig") if rule == "eig" else gain(model, post, i, "v", tw)) / cost[i] + 1e-12 * rng.random() for i in cand]
    return cand[int(np.argmax(sc))]

def run_adaptive(model, rule, cand, draw, cmax, rng, cost, stop=None):
    M = model.batch; ll = np.zeros(model.G); cum = 0.; picks = []; states = [(0., ll.copy(), 0)]
    while True:
        i = choose(model, rule, cand, softmax_ll(ll), rng, cost, picks)
        if cum + cost[i] * M > cmax: break
        y = draw(i, M, rng); ll = ll + y * model.logP[i] + (M - y) * model.log1P[i]; cum += cost[i] * M; picks.append(i)
        states.append((cum, ll.copy(), len(picks)))
        if stop is not None and stop(ll): break
    return states, picks

def state_at(states, T):
    return [s for s in states if s[0] <= T][-1]

