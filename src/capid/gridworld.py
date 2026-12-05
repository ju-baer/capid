"""Vectorised multi-step key-door gridworld (numpy). The same latent (c, c_obs, s) as every other tier is rendered as:
   cue   : one-hot colour c_obs shown to the agent (needs the rule theta to map colour -> door)  [mechanism]
   flag  : one-hot over doors marking RULES[s]                                                      [shortcut]
   doors : fixed at the 4 edge midpoints; door 0 is the high-prior door (base rate of c=0)         [prior]
Reaching door d ends the episode; reward 1 iff d == RULES[rule][c]. Horizon T = 2*size."""
from __future__ import annotations
import numpy as np
from .spec import sample_obs, RULES

MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])

def door_cells(size):
    m = size // 2; return np.array([[0, m], [size - 1, m], [m, 0], [m, size - 1]])      # door 0 = top-middle

class KeyDoorVec:
    N_ACT = 5
    def __init__(self, n_envs, spec, rng, size=5, scales=(1.0, 1.0), auto_reset=True, rho_override=None):
        self.n, self.spec, self.rng, self.size, self.scales, self.auto = n_envs, spec, rng, size, scales, auto_reset
        self.T = 2 * size; self.doors = door_cells(size); self.obs_dim = size * size + 4 + 4 + 1
        self.reset_all()

    def _sample(self, k):
        c, c_obs, s = sample_obs(self.spec, k, self.rng); return c, c_obs, s

    def reset_all(self):
        self.c, self.c_obs, self.s = self._sample(self.n); c = self.size // 2
        self.pos = np.tile([c, c], (self.n, 1)); self.t = np.zeros(self.n, int); self.finished = np.zeros(self.n, bool)
        return self.obs()

    def obs(self):
        o = np.zeros((self.n, self.obs_dim), np.float32); r = np.arange(self.n)
        o[r, self.pos[:, 0] * self.size + self.pos[:, 1]] = 1.0; b = self.size ** 2
        o[r, b + self.c_obs] = self.scales[0]                                           # cue colour
        flag_door = RULES[0][self.s]            # flag is a door marker; independent of the (possibly remapped) rule; o[r, b + 4 + flag_door] = self.scales[1]
        o[:, -1] = self.t / self.T; return o

    def step(self, a):
        a = np.asarray(a); active = ~self.finished
        if self.spec.get("slip", 0.0) > 0: a = np.where(self.rng.random(self.n) < self.spec["slip"], self.rng.integers(0, 5, self.n), a)
        self.pos = np.where(active[:, None], np.clip(self.pos + MOVES[a], 0, self.size - 1), self.pos); self.t += active
        hit = (self.pos[:, None, :] == self.doors[None]).all(2)                          # (n, 4)
        reached = active & hit.any(1); door = hit.argmax(1)
        target = RULES[self.spec["rule"]][self.c]
        rew = (reached & (door == target)).astype(np.float32); done = reached | (active & (self.t >= self.T))
        out_done = done.copy(); self.finished |= done
        if self.auto and done.any():
            k = int(done.sum()); c, c_obs, s = self._sample(k); self.c[done], self.c_obs[done], self.s[done] = c, c_obs, s
            m = self.size // 2; self.pos[done] = m; self.t[done] = 0; self.finished[done] = False
        return self.obs(), rew, out_done

def scripted_success(spec, n=1000, seed=0, size=5, policy="mech"):
    """Unit-test helper: a hand-written navigator that goes to the door chosen by `policy`."""
    rng = np.random.default_rng(seed); env = KeyDoorVec(n, spec, rng, size, auto_reset=False); total = np.zeros(n)
    tgt = RULES[0][env.c_obs] if policy == "mech" else (RULES[0][env.s] if policy == "short" else np.zeros(n, int))
    goal = env.doors[tgt]
    for _ in range(env.T):
        d = goal - env.pos; a = np.where(np.abs(d[:, 0]) > 0, np.where(d[:, 0] < 0, 0, 1), np.where(d[:, 1] < 0, 2, 3))
        a = np.where((d == 0).all(1), 4, a); _, r, _ = env.step(a); total += r
    return float((total > 0).mean())
