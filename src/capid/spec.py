"""Intervention specs, the latent-state sampler, validity checks, and the toy pure mechanisms.

Latent structure shared by every tier (toy / gridworld PPO / LLM):
  c      latent task state (4 values), drawn from a base-rate distribution
  c_obs  what a *mechanism* agent perceives about c (noise_c corrupts it)
  s      nuisance marker; equals c w.p. rho, otherwise a uniformly random wrong value
The task rule theta maps c -> correct action (RULES[rule]); interventions act only on psi
(c_dist, rho, noise_c) and are rejected if they change theta or oracle solvability.
"""
from __future__ import annotations
import numpy as np

P_SKEW = 0.8
C_DISTS = {
    "skew": np.array([P_SKEW] + [(1 - P_SKEW) / 3] * 3),
    "uniform": np.ones(4) / 4,
    "mild": np.array([.5, .3, .1, .1]),
    "skew1": np.array([.1, .6, .2, .1]),
    "always0": np.array([1., 0., 0., 0.]),
}
RULES = [np.array([0, 2, 3, 1]), np.array([1, 3, 0, 2])]   # rule 0 = task; rule 1 = remapped (invalid decoy)
KNAMES = ("mech", "short", "prior")


def spec(key, c_dist="skew", rho=1.0, noise_c=0.0, rule=0, slip=0.0, cost=1.0, rho_choices=None, name=None):
    return dict(key=key, name=name or key, c_dist=c_dist, rho=rho, noise_c=noise_c, rule=rule,
                slip=slip, cost=cost, rho_choices=rho_choices)


def sample_obs(sp, n, rng):
    c = rng.choice(4, size=n, p=C_DISTS[sp["c_dist"]])
    rho = sp["rho"] if sp.get("rho_choices") is None else rng.choice(np.asarray(sp["rho_choices"]), size=n)
    s = np.where(rng.random(n) < rho, c, (c + rng.integers(1, 4, n)) % 4)
    c_obs = np.where(rng.random(n) < sp["noise_c"], rng.integers(0, 4, n), c)
    return c, c_obs, s


def oracle_success(sp, n, rng):
    c, _, _ = sample_obs(sp, n, rng)
    a = np.where(rng.random(n) < sp["slip"], rng.integers(0, 4, n), RULES[sp["rule"]][c])
    return float((a == RULES[sp["rule"]][c]).mean())


def is_valid(sp, rng):
    """theta preserved AND oracle (knows latent state + current rule) still solves the task."""
    return sp["rule"] == 0 and oracle_success(sp, 20000, rng) >= 0.999


def diag_family(rho_rev=0.0):
    """Diagnostic intervention family. I8/I9 are INVALID decoys. rho_rev weakens every reversal (overlap ablation)."""
    fam = [
        spec("I0", name="I0 train (IID)"),
        spec("I1", rho=rho_rev, name="I1 corr-reversal"),
        spec("I2", rho=0.25, name="I2 nuisance-random"),
        spec("I3", rho=0.6, name="I3 partial-corr"),
        spec("I4", c_dist="uniform", cost=2.0, name="I4 base-rate flip"),
        spec("I5", c_dist="uniform", rho=rho_rev, cost=2.0, name="I5 flip+reversal"),
        spec("I6", noise_c=0.5, cost=1.5, name="I6 percept-noise"),
        spec("I7", c_dist="uniform", rho=rho_rev, noise_c=0.5, cost=2.5, name="I7 noise+reversal"),
        spec("I8", rule=1, name="I8 rule-remap [INVALID]"),
        spec("I9", slip=0.5, name="I9 action-slip [INVALID]"),
    ]
    rng = np.random.default_rng(0)
    for sp in fam: sp["valid"] = bool(is_valid(sp, rng))
    return fam


def heldout_family():
    """Structural shifts NOT used by the diagnostic design (different base rates / correlations / noise combos)."""
    return [
        spec("H1", c_dist="mild", rho=.15, noise_c=.25), spec("H2", c_dist="uniform", rho=.5, noise_c=.35),
        spec("H3", c_dist="skew1", rho=.3, noise_c=.1), spec("H4", c_dist="mild", rho=.9, noise_c=.4),
        spec("H5", c_dist="skew", rho=.1, noise_c=.15), spec("H6", c_dist="uniform", rho=.75, noise_c=.2),
    ]


# ---------------- toy pure mechanisms (Tier 0/1 ground truth) ----------------
def q_for_iid(target=0.8): return (target - .25) / .75

def toy_agents(q):
    def mix(a, n, rng): return np.where(rng.random(n) < q, a, rng.integers(0, 4, n))
    mech = lambda c_obs, s, rng: mix(RULES[0][c_obs], len(s), rng)
    short = lambda c_obs, s, rng: mix(RULES[0][s], len(s), rng)
    prior = lambda c_obs, s, rng: np.zeros(len(s), dtype=int)
    gated = lambda c_obs, s, rng: mix(np.where(s == c_obs, RULES[0][c_obs], 0), len(s), rng)   # unmodelled 4th mechanism
    return dict(mech=mech, short=short, prior=prior, gated=gated)

def toy_success(sp, agent, n, rng):
    c, c_obs, s = sample_obs(sp, n, rng)
    a = agent(c_obs, s, rng)
    a = np.where(rng.random(n) < sp["slip"], rng.integers(0, 4, n), a)
    return float((a == RULES[sp["rule"]][c]).mean())

def toy_A(specs, n, rng, q=None, names=KNAMES):
    ag = toy_agents(q_for_iid() if q is None else q)
    return np.array([[toy_success(sp, ag[k], n, rng) for k in names] for sp in specs])

# ---------------- reference training distributions (used by RL and LLM tiers) ----------------
REF_SPECS = {   # pure mechanisms *by construction of the training distribution*
    "mech": spec("ref-mech", c_dist="uniform", rho=0.25),                    # marker + base rate uninformative -> must learn the rule
    "short": spec("ref-short", c_dist="uniform", rho=1.0, noise_c=1.0),     # cue uninformative, marker perfect -> follow the marker
    "prior": spec("ref-prior", c_dist="always0", rho=0.25, noise_c=1.0),    # answer constant -> learns the fixed action
}
TRAIN_SPEC = spec("train", name="train (IID)")     # standard training/evaluation distribution
