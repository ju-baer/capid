"""Job lists (no torch needed) shared by the notebook and the CLI."""
# from .spec import KNAMES

# def rl_jobs(cfg, use_gpu=False):
#     c = cfg["rl"]
#     refs = [dict(kind="ref", name=k, seed=s, cfg=cfg, use_gpu=use_gpu) for k in KNAMES for s in c["ref_seeds"]]
#     learned = [dict(kind="learned", name=n, seed=s, cfg=cfg, use_gpu=use_gpu) for n in c["conds"] for s in range(c["learned_seeds"])]
#     return refs + learned

# def llm_jobs(cfg):
#     c = cfg["llm"]; out = []
#     for m in c["models"]:
#         out += [dict(kind="ref", name=k, seed=s, cfg=cfg, model=m) for k in KNAMES for s in c["ref_seeds"]]
#         out += [dict(kind="learned", name=n, seed=s, cfg=cfg, model=m) for n in c["conds"] for s in range(c["learned_seeds"])]
#     return out



"""Job lists + budget planner (no torch)."""
import pandas as pd
from .spec import KNAMES

def rl_jobs(cfg, use_gpu=False):
    c = cfg["rl"]
    return [dict(kind="ref", name=k, seed=s, cfg=cfg, use_gpu=use_gpu) for k in KNAMES for s in c["ref_seeds"]] + \
           [dict(kind="learned", name=n, seed=s, cfg=cfg, use_gpu=use_gpu) for n in c["conds"] for s in range(c["learned_seeds"])]

def llm_jobs(cfg, exp="main", models=None):
    c = cfg["llm"]; names = KNAMES + (("pos",) if exp == "U" else ()); out = []
    for m in (models or c[f"models_{exp}"]):
        out += [dict(kind="ref", name=k, seed=s, cfg=cfg, model=m, exp=exp) for k in names for s in c["ref_seeds"]]
        out += [dict(kind="learned", name=n, seed=s, cfg=cfg, model=m, exp=exp) for n in c[f"conds_{exp}"] for s in range(c["learned_seeds"])]
    return out

def budget_plan(cfg, jobs):
    """Rough planning numbers from cfg['llm']['zoo'][model]['min_per_job'] and cfg['llm']['price_per_hour'] (EDIT these after the first calibration run)."""
    c = cfg["llm"]; rows = {}
    for j in jobs:
        z = c["zoo"][j["model"]]; r = rows.setdefault(j["model"], dict(gpu=z["gpu"], jobs=0, hours=0.0)); r["jobs"] += 1; r["hours"] += z["min_per_job"] / 60
    df = pd.DataFrame(rows).T; df["usd"] = [h * c["price_per_hour"][g] for g, h in zip(df.gpu, df.hours)]; df.loc["TOTAL"] = ["", df.jobs.sum(), df.hours.sum(), df.usd.sum()]; return df

