"""Tier-1 controlled experiments: truth = known mixture. Deterministic per trial id => trivially parallel (local pool or Modal .map)."""
# from __future__ import annotations
# import json, functools
# import numpy as np
# from .spec import diag_family, toy_A
# from .inference import MixtureModel, summarize
# from .design import run_adaptive, state_at

# METHODS = {  # name: (rule, may_pick_invalid)
#     "IID-only": ("iid", False), "random": ("random", False), "uncertainty": ("unc", False),
#     "EIG": ("eig", False), "A-opt": ("aopt", False), "targeted": ("targ", False), "targeted-noval": ("targ", True),
# }

# class World:
#     def __init__(self, cfg):
#         c = cfg["controlled"]; self.cfg = cfg
#         self.ints = diag_family(c.get("rho_rev", 0.0)); self.nI = len(self.ints)
#         self.valid = [i for i, s in enumerate(self.ints) if s["valid"]]; self.allidx = list(range(self.nI))
#         self.cost = np.array([s["cost"] for s in self.ints])
#         self.A_true = toy_A(self.ints, 400_000, np.random.default_rng([cfg["seed"], 1]))
#         self.A_hat = toy_A(self.ints, c["n_ref"], np.random.default_rng([cfg["seed"], 2]))     # what an evaluator really has
#         self.model = MixtureModel(self.A_hat, c["grid_n"], "linear", c["batch"])

# @functools.lru_cache(maxsize=4)
# def _world(cfg_json): return World(json.loads(cfg_json))
# def get_world(cfg): return _world(json.dumps(cfg, sort_keys=True))

# def _compact(s):
#     return {k: (float(v) if not isinstance(v, (int, float, bool)) else v) for k, v in s.items() if k not in ("est", "post")} | dict(est=s["est"].tolist())

# def run_trial(world, trial_id):
#     cfg = world.cfg; c = cfg["controlled"]; model = world.model; budgets = c["budgets"]
#     rng = np.random.default_rng([cfg["seed"], 3, trial_id]); w_true = model.grid[rng.integers(model.G)]
#     p_true = world.A_true @ w_true; draw = lambda i, M, rg: rg.binomial(M, p_true[i])
#     out = dict(trial=trial_id, w_true=w_true.tolist(), res={}, optstop={})
#     for mi, (m, (rule, noval)) in enumerate(METHODS.items()):
#         r = np.random.default_rng([cfg["seed"], 4, trial_id, mi]); cand = world.allidx if noval else world.valid
#         states, picks = run_adaptive(model, rule, cand, draw, max(budgets), r, world.cost)
#         out["res"][m] = [_compact(summarize(model, state_at(states, T)[1], c["delta"], w_true)) for T in budgets]
#         out.setdefault("picks", {})[m] = [int(i) for i in picks]
#     for region in ("any", "lr"):            # optional stopping: stop as soon as a certificate is issued
#         stop = lambda ll, region=region: summarize(model, ll, c["delta"])[f"dec_{region}"] != 0
#         r = np.random.default_rng([cfg["seed"], 5, trial_id]); states, _ = run_adaptive(model, "targ", world.valid, draw, max(budgets), r, world.cost, stop)
#         cum, ll, _ = states[-1]; s = summarize(model, ll, c["delta"], w_true)
#         out["optstop"][region] = dict(cost=cum, dec=s[f"dec_{region}"], covered=s[f"cov_{region}"], certified=s[f"dec_{region}"] != 0,
#                                        wrong=(s[f"dec_{region}"] != 0) and (s[f"dec_{region}"] != (1 if w_true[0] >= .5 else -1)))
#     return out

# def run_chunk(cfg, ids):
#     w = get_world(cfg); return [run_trial(w, int(t)) for t in ids]

# def aggregate(trials, budgets):
#     """-> {method: {metric: array(trials, budgets)}}"""
#     out = {}
#     for m in trials[0]["res"]:
#         keys = [k for k in trials[0]["res"][m][0] if k != "est"]
#         out[m] = {k: np.array([[b[k] for b in t["res"][m]] for t in trials], float) for k in keys}
#     return out


"""Tier-1 controlled experiments. [v3: adds seq/static c-optimal competitors]"""
from __future__ import annotations
import json, functools
import numpy as np
from .spec import diag_family, toy_A
from .inference import MixtureModel, summarize
from .design import run_adaptive, state_at

METHODS = {  # name: (rule, may_pick_invalid)
    "IID-only": ("iid", False), "random": ("random", False), "uncertainty": ("unc", False),
    "EIG": ("eig", False), "A-opt": ("aopt", False), "seq c-opt": ("gcopt", False), "static c-opt": ("scopt", False),
    "targeted": ("targ", False), "targeted-noval": ("targ", True),
}

class World:
    def __init__(self, cfg):
        c = cfg["controlled"]; self.cfg = cfg
        self.ints = diag_family(c.get("rho_rev", 0.0)); self.nI = len(self.ints)
        self.valid = [i for i, s in enumerate(self.ints) if s["valid"]]; self.allidx = list(range(self.nI))
        self.cost = np.array([s["cost"] for s in self.ints])
        self.A_true = toy_A(self.ints, 400_000, np.random.default_rng([cfg["seed"], 1]))
        self.A_hat = toy_A(self.ints, c["n_ref"], np.random.default_rng([cfg["seed"], 2]))
        self.model = MixtureModel(self.A_hat, c["grid_n"], "linear", c["batch"])

@functools.lru_cache(maxsize=4)
def _world(cfg_json): return World(json.loads(cfg_json))
def get_world(cfg): return _world(json.dumps(cfg, sort_keys=True))

def _compact(s):
    return {k: (float(v) if not isinstance(v, (int, float, bool)) else v) for k, v in s.items() if k not in ("est", "post")} | dict(est=s["est"].tolist())

def run_trial(world, trial_id):
    cfg = world.cfg; c = cfg["controlled"]; model = world.model; budgets = c["budgets"]
    rng = np.random.default_rng([cfg["seed"], 3, trial_id]); w_true = model.grid[rng.integers(model.G)]
    p_true = world.A_true @ w_true; draw = lambda i, M, rg: rg.binomial(M, p_true[i])
    out = dict(trial=trial_id, w_true=w_true.tolist(), res={}, optstop={})
    for mi, (m, (rule, noval)) in enumerate(METHODS.items()):
        r = np.random.default_rng([cfg["seed"], 4, trial_id, mi]); cand = world.allidx if noval else world.valid
        states, picks = run_adaptive(model, rule, cand, draw, max(budgets), r, world.cost)
        out["res"][m] = [_compact(summarize(model, state_at(states, T)[1], c["delta"], w_true)) for T in budgets]
        out.setdefault("picks", {})[m] = [int(i) for i in picks]
    for region in ("any", "lr"):
        stop = lambda ll, region=region: summarize(model, ll, c["delta"])[f"dec_{region}"] != 0
        r = np.random.default_rng([cfg["seed"], 5, trial_id]); states, _ = run_adaptive(model, "targ", world.valid, draw, max(budgets), r, world.cost, stop)
        cum, ll, _ = states[-1]; s = summarize(model, ll, c["delta"], w_true)
        out["optstop"][region] = dict(cost=cum, dec=s[f"dec_{region}"], covered=s[f"cov_{region}"], certified=s[f"dec_{region}"] != 0,
                                       wrong=(s[f"dec_{region}"] != 0) and (s[f"dec_{region}"] != (1 if w_true[0] >= .5 else -1)))
    return out

def run_chunk(cfg, ids):
    w = get_world(cfg); return [run_trial(w, int(t)) for t in ids]

def aggregate(trials, budgets):
    out = {}
    for m in trials[0]["res"]:
        keys = [k for k in trials[0]["res"][m][0] if k != "est"]
        out[m] = {k: np.array([[b[k] for b in t["res"][m]] for t in trials], float) for k in keys}
    return out
