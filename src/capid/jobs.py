"""Job lists (no torch needed) shared by the notebook and the CLI."""
from .spec import KNAMES

def rl_jobs(cfg, use_gpu=False):
    c = cfg["rl"]
    refs = [dict(kind="ref", name=k, seed=s, cfg=cfg, use_gpu=use_gpu) for k in KNAMES for s in c["ref_seeds"]]
    learned = [dict(kind="learned", name=n, seed=s, cfg=cfg, use_gpu=use_gpu) for n in c["conds"] for s in range(c["learned_seeds"])]
    return refs + learned

def llm_jobs(cfg):
    c = cfg["llm"]; out = []
    for m in c["models"]:
        out += [dict(kind="ref", name=k, seed=s, cfg=cfg, model=m) for k in KNAMES for s in c["ref_seeds"]]
        out += [dict(kind="learned", name=n, seed=s, cfg=cfg, model=m) for n in c["conds"] for s in range(c["learned_seeds"])]
    return out
