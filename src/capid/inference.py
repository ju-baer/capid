"""Likelihood inference for capability mixtures w in the K=3 simplex (grid posterior), two links, two regions."""
# from __future__ import annotations
# import numpy as np
# from scipy.stats import binom


# def simplex_grid(n):
#     return np.array([(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)])

# def _logit(a): a = np.clip(a, 1e-4, 1 - 1e-4); return np.log(a / (1 - a))
# def _sig(z): return 1 / (1 + np.exp(-z))


# class MixtureModel:
#     """p_i(w) = A_i . w  (link='linear')   or   sigmoid(logit(A_i) . w)  (link='logit', logit-additive mixing)."""
#     def __init__(self, A, grid_n=40, link="linear", batch=20, eps=1e-3):
#         self.A = np.clip(np.asarray(A, float), 1e-4, 1 - 1e-4); self.link = link; self.batch = batch
#         self.grid = simplex_grid(grid_n); self.G = len(self.grid); self.nI = self.A.shape[0]
#         self.P = np.clip(self.predict_rows(self.A, self.grid.T), eps, 1 - eps)          # (nI, G)
#         self.logP, self.log1P = np.log(self.P), np.log1p(-self.P); self._PM = None

#     def predict_rows(self, A_rows, W):
#         A_rows = np.clip(np.asarray(A_rows, float), 1e-4, 1 - 1e-4)
#         return A_rows @ W if self.link == "linear" else _sig(_logit(A_rows) @ W)

#     @property
#     def PM(self):          # (nI, G, batch+1) binomial pmf of one adaptive round
#         if self._PM is None:
#             ks = np.arange(self.batch + 1)[None, :]
#             self._PM = np.array([binom.pmf(ks, self.batch, self.P[i][:, None]) for i in range(self.nI)])
#         return self._PM

#     def loglik(self, y, n, idx):
#         y = np.asarray(y, float); n = np.asarray(n, float); idx = np.asarray(idx)
#         return (y[:, None] * self.logP[idx] + (n - y)[:, None] * self.log1P[idx]).sum(0)


# def softmax_ll(ll):
#     z = np.exp(ll - ll.max()); return z / z.sum()

# def _dec(grid, mask):
#     wm = grid[mask, 0]; return 1 if wm.min() >= .5 else (-1 if wm.max() < .5 else 0)

# def summarize(model, ll, delta=0.05, w_true=None):
#     """Both confidence regions:  lr = fixed-n likelihood-ratio region;  any = anytime-valid region (Ville / flat-prior e-process):
#        keep w iff L(w) > delta * mean_w' L(w').  Valid under optional stopping (model correct, truth on grid)."""
#     post = softmax_ll(ll); est = post @ model.grid
#     lse = ll.max() + np.log(np.exp(ll - ll.max()).sum())
#     m_lr = ll >= ll.max() + np.log(delta); m_any = ll > np.log(delta) + lse - np.log(model.G)
#     out = dict(est=est, dec_lr=_dec(model.grid, m_lr), dec_any=_dec(model.grid, m_any), size_lr=float(m_lr.mean()),
#                size_any=float(m_any.mean()), p_mech=float(post[model.grid[:, 0] >= .5].sum()))
#     if w_true is not None:
#         gi = int(np.argmin(np.abs(model.grid - w_true).sum(1)))
#         out.update(mae=float(abs(est[0] - w_true[0])), l1=float(np.abs(est - w_true).sum()), cov_lr=bool(m_lr[gi]), cov_any=bool(m_any[gi]))
#     return out

# def deviance(model, y, n, idx, ll):
#     gi = int(np.argmax(ll)); p = model.P[np.asarray(idx), gi]; y = np.asarray(y, float); n = np.asarray(n, float)
#     t1 = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / (n * p)), 0.)
#     t2 = np.where(n - y > 0, (n - y) * np.log(np.maximum(n - y, 1e-12) / (n * (1 - p))), 0.)
#     return float(2 * (t1 + t2).sum())



"""Likelihood inference for capability mixtures w in the K-simplex (grid posterior), two links, two regions. [v3: general K]"""
from __future__ import annotations
import numpy as np
from itertools import combinations
from scipy.stats import binom


def simplex_grid(n, K=3):
    if K == 3:
        return np.array([(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)])
    pts = []
    for bars in combinations(range(n + K - 1), K - 1):            # stars and bars
        prev, parts = -1, []
        for b in bars: parts.append(b - prev - 1); prev = b
        parts.append(n + K - 1 - prev - 1); pts.append(parts)
    return np.array(pts) / n

def _logit(a): a = np.clip(a, 1e-4, 1 - 1e-4); return np.log(a / (1 - a))
def _sig(z): return 1 / (1 + np.exp(-z))


class MixtureModel:
    """p_i(w) = A_i . w  (link='linear')   or   sigmoid(logit(A_i) . w)  (link='logit'). K = A.shape[1] (use grid_n~20 for K=4)."""
    def __init__(self, A, grid_n=40, link="linear", batch=20, eps=1e-3):
        self.A = np.clip(np.asarray(A, float), 1e-4, 1 - 1e-4); self.link = link; self.batch = batch
        self.K = self.A.shape[1]; self.grid = simplex_grid(grid_n, self.K); self.G = len(self.grid); self.nI = self.A.shape[0]
        self.P = np.clip(self.predict_rows(self.A, self.grid.T), eps, 1 - eps)          # (nI, G)
        self.logP, self.log1P = np.log(self.P), np.log1p(-self.P); self._PM = None

    def predict_rows(self, A_rows, W):
        A_rows = np.clip(np.asarray(A_rows, float), 1e-4, 1 - 1e-4)
        return A_rows @ W if self.link == "linear" else _sig(_logit(A_rows) @ W)

    @property
    def PM(self):
        if self._PM is None:
            ks = np.arange(self.batch + 1)[None, :]
            self._PM = np.array([binom.pmf(ks, self.batch, self.P[i][:, None]) for i in range(self.nI)])
        return self._PM

    def loglik(self, y, n, idx):
        y = np.asarray(y, float); n = np.asarray(n, float); idx = np.asarray(idx)
        return (y[:, None] * self.logP[idx] + (n - y)[:, None] * self.log1P[idx]).sum(0)


def softmax_ll(ll):
    z = np.exp(ll - ll.max()); return z / z.sum()

def _dec(grid, mask):
    wm = grid[mask, 0]; return 1 if wm.min() >= .5 else (-1 if wm.max() < .5 else 0)

def anytime_mask(model, ll, delta):
    lse = ll.max() + np.log(np.exp(ll - ll.max()).sum()); return ll > np.log(delta) + lse - np.log(model.G)

def summarize(model, ll, delta=0.05, w_true=None):
    """lr = fixed-n likelihood-ratio region; any = anytime-valid region (Ville, flat-prior e-process): keep w iff L(w) > delta*mean L."""
    post = softmax_ll(ll); est = post @ model.grid
    m_lr = ll >= ll.max() + np.log(delta); m_any = anytime_mask(model, ll, delta)
    out = dict(est=est, dec_lr=_dec(model.grid, m_lr), dec_any=_dec(model.grid, m_any), size_lr=float(m_lr.mean()),
               size_any=float(m_any.mean()), p_mech=float(post[model.grid[:, 0] >= .5].sum()))
    if w_true is not None:
        gi = int(np.argmin(np.abs(model.grid - w_true).sum(1)))
        out.update(mae=float(abs(est[0] - w_true[0])), l1=float(np.abs(est - w_true).sum()), cov_lr=bool(m_lr[gi]), cov_any=bool(m_any[gi]))
    return out

def deviance(model, y, n, idx, ll):
    gi = int(np.argmax(ll)); p = model.P[np.asarray(idx), gi]; y = np.asarray(y, float); n = np.asarray(n, float)
    t1 = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / (n * p)), 0.)
    t2 = np.where(n - y > 0, (n - y) * np.log(np.maximum(n - y, 1e-12) / (n * (1 - p))), 0.)
    return float(2 * (t1 + t2).sum())

