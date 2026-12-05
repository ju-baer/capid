"""Minimal PPO (clip) actor-critic for KeyDoorVec. Torch is imported lazily-at-module-level: only import this on Modal workers."""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn
from .gridworld import KeyDoorVec


class AC(nn.Module):
    def __init__(self, obs_dim, n_act, hidden=128):
        super().__init__()
        self.hidden = hidden
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_act); self.v = nn.Linear(hidden, 1)
    def forward(self, x):
        h = self.body(x); return self.pi(h), self.v(h).squeeze(-1)


def train_ppo(spec, total_steps, seed, size=5, hidden=128, scales=(1.0, 1.0), reward="true", init_state=None,
              ent_coef=0.01, lr=3e-4, n_envs=64, rollout=16, epochs=4, mb=256, gamma=0.99, lam=0.95, clip=0.2, device="cpu"):
    """reward='random' replaces the terminal reward by a fair coin (spurious-reward control)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    env = KeyDoorVec(n_envs, spec, rng, size, scales); net = AC(env.obs_dim, env.N_ACT, hidden).to(device)
    if init_state is not None: net.load_state_dict(init_state)
    opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5); obs = env.obs()
    for _ in range(max(1, total_steps // (n_envs * rollout))):
        O = np.zeros((rollout, n_envs, env.obs_dim), np.float32); A = np.zeros((rollout, n_envs), np.int64)
        LP = np.zeros((rollout, n_envs), np.float32); V = np.zeros((rollout, n_envs), np.float32)
        R = np.zeros((rollout, n_envs), np.float32); D = np.zeros((rollout, n_envs), np.float32)
        for t in range(rollout):
            with torch.no_grad():
                lg, v = net(torch.as_tensor(obs, device=device)); dist = torch.distributions.Categorical(logits=lg)
                a = dist.sample(); lp = dist.log_prob(a)
            nobs, r, done = env.step(a.cpu().numpy())
            if reward == "random": r = np.where(done, (rng.random(n_envs) < .5), 0.).astype(np.float32)
            O[t], A[t], LP[t], V[t], R[t], D[t] = obs, a.cpu().numpy(), lp.cpu().numpy(), v.cpu().numpy(), r, done.astype(np.float32); obs = nobs
        with torch.no_grad(): lv = net(torch.as_tensor(obs, device=device))[1].cpu().numpy()
        adv = np.zeros_like(R); last = 0.
        for t in reversed(range(rollout)):
            nv = lv if t == rollout - 1 else V[t + 1]; nd = 1. - D[t]
            delta = R[t] + gamma * nv * nd - V[t]; last = delta + gamma * lam * nd * last; adv[t] = last
        ret = adv + V
        fO = torch.as_tensor(O.reshape(-1, env.obs_dim), device=device); fA = torch.as_tensor(A.reshape(-1), device=device)
        fLP = torch.as_tensor(LP.reshape(-1), device=device); fAdv = torch.as_tensor(adv.reshape(-1), device=device); fRet = torch.as_tensor(ret.reshape(-1), device=device)
        fAdv = (fAdv - fAdv.mean()) / (fAdv.std() + 1e-8); B = fO.shape[0]
        for _e in range(epochs):
            perm = torch.randperm(B, device=device)
            for i in range(0, B, mb):
                ix = perm[i:i + mb]; lg, v = net(fO[ix]); dist = torch.distributions.Categorical(logits=lg)
                ratio = (dist.log_prob(fA[ix]) - fLP[ix]).exp()
                pg = -torch.min(ratio * fAdv[ix], ratio.clamp(1 - clip, 1 + clip) * fAdv[ix]).mean()
                loss = pg + 0.5 * ((v - fRet[ix]) ** 2).mean() - ent_coef * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
    return net


@torch.no_grad()
def evaluate(net, spec, n, seed, size=5, scales=(1.0, 1.0), device="cpu"):
    """One episode per env (no auto-reset => no early-finisher bias). Returns (success prob, mean policy entropy)."""
    rng = np.random.default_rng(seed); env = KeyDoorVec(n, spec, rng, size, scales, auto_reset=False)
    succ = np.zeros(n); ents = []; obs = env.obs()
    for _ in range(env.T):
        lg, _v = net(torch.as_tensor(obs, device=device)); dist = torch.distributions.Categorical(logits=lg)
        obs, r, _d = env.step(dist.sample().cpu().numpy()); succ += r; ents.append(float(dist.entropy().mean()))
    return float((succ > 0).mean()), float(np.mean(ents))
