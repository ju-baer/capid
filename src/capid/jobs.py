"""Job lists + budget planner (no torch). v3.1: task family and learned-seed offset (fresh seeds for confirmatory runs)."""
import pandas as pd
from .spec import KNAMES

def rl_jobs(cfg, use_gpu=False):
    c = cfg["rl"]; off = c.get("seed_offset", 0)
    return [dict(kind="ref", name=k, seed=s, cfg=cfg, use_gpu=use_gpu) for k in KNAMES for s in c["ref_seeds"]] + \
           [dict(kind="learned", name=n, seed=s, cfg=cfg, use_gpu=use_gpu) for n in c["conds"] for s in range(off, off + c["learned_seeds"])]

def llm_jobs(cfg, exp="main", models=None, task="table"):
    c = cfg["llm"]; names = KNAMES + (("pos",) if exp == "U" else ()); off = c.get("seed_offset", 0); out = []
    for m in (models or c.get(f"models_{exp}_{task}", c[f"models_{exp}"])):
        out += [dict(kind="ref", name=k, seed=s, cfg=cfg, model=m, exp=exp, task=task) for k in names for s in c["ref_seeds"]]
        out += [dict(kind="learned", name=n, seed=s, cfg=cfg, model=m, exp=exp, task=task) for n in c[f"conds_{exp}"] for s in range(off, off + c["learned_seeds"])]
    return out

def budget_plan(cfg, jobs):
    c = cfg["llm"]; rows = {}
    for j in jobs:
        z = c["zoo"][j["model"]]; r = rows.setdefault(j["model"], dict(gpu=z["gpu"], jobs=0, hours=0.0)); r["jobs"] += 1; r["hours"] += z["min_per_job"] / 60
    df = pd.DataFrame(rows).T; df["usd"] = [h * c["price_per_hour"][g] for g, h in zip(df.gpu, df.hours)]; df.loc["TOTAL"] = ["", df.jobs.sum(), df.hours.sum(), df.usd.sum()]; return df
