"""Tier 2: PPO agents in the key-door gridworld. One job = train one agent + measure p_true on every diagnostic and held-out spec."""
from __future__ import annotations
import copy
from .spec import REF_SPECS, TRAIN_SPEC, diag_family, heldout_family, spec

# LEARNED = {   # condition -> training knobs (what could plausibly make an agent lean on mechanism / shortcut / prior)
#     "standard": {},
#     "rho0.8": dict(train=spec("tr", rho=0.8)),
#     "domain_rand": dict(train=spec("tr", rho_choices=[0, .25, .5, .75, 1.])),
#     "flag_salient": dict(scales=(0.3, 3.0)),
#     "cue_salient": dict(scales=(3.0, 0.3)),
#     "prior_init+random": dict(init="prior", reward="random"),
#     "prior_init+true": dict(init="prior", reward="true"),
#     "small_net": dict(hidden=16),
# }

# def eval_specs():
#     return [s for s in diag_family() if s["valid"]] + heldout_family()

# def train_condition(name, seed, cfg, device="cpu"):
#     from .ppo import train_ppo
#     k = LEARNED[name]; size = cfg["size"]; scales = k.get("scales", (1.0, 1.0)); hidden = k.get("hidden", 128); steps = cfg["learned_steps"]
#     tseed = 1000 + seed                                   # learned-agent seeds never collide with reference seeds
#     if "init" in k:                                       # pretrain a 'prior' policy, then fine-tune briefly (spurious-reward / amplification setting)
#         base = train_ppo(REF_SPECS["prior"], steps // 2, tseed, size, hidden, scales, device=device)
#         net = train_ppo(k.get("train", TRAIN_SPEC), max(1, int(steps * .15)), tseed + 1, size, hidden, scales, reward=k["reward"], init_state=base.state_dict(), device=device)
#     else:
#         net = train_ppo(k.get("train", TRAIN_SPEC), steps, tseed, size, hidden, scales, device=device)
#     return net, scales

# def run_job(job):
#     import torch
#     from .ppo import train_ppo, evaluate
#     cfg = job["cfg"]["rl"]; kind, name, seed = job["kind"], job["name"], job["seed"]; size = cfg["size"]
#     device = "cuda" if torch.cuda.is_available() and job.get("use_gpu") else "cpu"
#     if kind == "ref": net, scales = train_ppo(REF_SPECS[name], cfg["ref_steps"], seed, size, device=device), (1.0, 1.0)
#     else: net, scales = train_condition(name, seed, cfg, device)
#     p = {}
#     for i, sp in enumerate(eval_specs()):
#         n = cfg["n_eval_diag"] if sp["key"].startswith("I") else cfg["n_eval_held"]
#         p[sp["key"]], _ = evaluate(net, sp, n, 7919 * seed + i, size, scales, device)
#     _, ent = evaluate(net, TRAIN_SPEC, cfg["n_eval_diag"], 31 + seed, size, scales, device)
#     return dict(tier="rl", model="ppo-mlp", kind=kind, name=name, seed=seed, entropy=ent, p_true=p)



"""Tier 2 (v3): PPO key-door agents; evaluation now includes exotic (non-spanned) shift family G1-G5."""
# from __future__ import annotations
# from .spec import REF_SPECS, TRAIN_SPEC, diag_family, heldout_family, spec
# from .gridworld import exotic_family

LEARNED = {
    "standard": {}, "rho0.8": dict(train=spec("tr", rho=0.8)), "domain_rand": dict(train=spec("tr", rho_choices=[0, .25, .5, .75, 1.])),
    "flag_salient": dict(scales=(0.3, 3.0)), "cue_salient": dict(scales=(3.0, 0.3)),
    "prior_init+random": dict(init="prior", reward="random"), "prior_init+true": dict(init="prior", reward="true"), "small_net": dict(hidden=16),
    "random_reward_scratch": dict(reward="random"),          # spurious-reward control without any pretrained prior
}
def eval_specs(): return [s for s in diag_family() if s["valid"]] + heldout_family() + exotic_family()
def family_of(key): return "spanned" if key.startswith("H") else ("exotic" if key.startswith("G") else "diag")

def train_condition(name, seed, cfg, device="cpu"):
    from .ppo import train_ppo
    k = LEARNED[name]; size = cfg["size"]; scales = k.get("scales", (1.0, 1.0)); hidden = k.get("hidden", 128); steps = cfg["learned_steps"]; tseed = 1000 + seed
    if "init" in k:
        base = train_ppo(REF_SPECS["prior"], steps // 2, tseed, size, hidden, scales, device=device)
        net = train_ppo(k.get("train", TRAIN_SPEC), max(1, int(steps * .15)), tseed + 1, size, hidden, scales, reward=k["reward"], init_state=base.state_dict(), device=device)
    else:
        net = train_ppo(k.get("train", TRAIN_SPEC), steps, tseed, size, hidden, scales, reward=k.get("reward", "true"), device=device)
    return net, scales

def run_job(job):
    import torch
    from .ppo import train_ppo, evaluate
    cfg = job["cfg"]["rl"]; kind, name, seed = job["kind"], job["name"], job["seed"]; size = cfg["size"]
    device = "cuda" if torch.cuda.is_available() and job.get("use_gpu") else "cpu"
    if kind == "ref": net, scales = train_ppo(REF_SPECS[name], cfg["ref_steps"], seed, size, device=device), (1.0, 1.0)
    else: net, scales = train_condition(name, seed, cfg, device)
    p = {}
    for i, sp in enumerate(eval_specs()):
        n = cfg["n_eval_diag"] if sp["key"].startswith("I") else cfg["n_eval_held"]; p[sp["key"]], _ = evaluate(net, sp, n, 7919 * seed + i, size, scales, device)
    _, ent = evaluate(net, TRAIN_SPEC, cfg["n_eval_diag"], 31 + seed, size, scales, device)
    return dict(tier="rl", model="ppo-mlp", kind=kind, name=name, seed=seed, entropy=ent, p_true=p)
