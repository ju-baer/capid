"""Modal app (v3). Auth: `modal setup`.  HF gated models: Modal HF integration / secret exposing HF_TOKEN
(name via env CAPID_HF_SECRET, default 'huggingface-secret').  GPUs: L40S (<=3B), A100-80GB (7-9B), H100 (7-14B, fastest)."""
import os, json, modal

app = modal.App("capid")
hf_cache = modal.Volume.from_name("capid-hf-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name(os.environ.get("CAPID_HF_SECRET", "huggingface-secret"))
cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "scipy", "pandas").add_local_python_source("capid")
torch_image = (modal.Image.debian_slim(python_version="3.11")
               .pip_install("numpy", "scipy", "pandas", "torch", "transformers", "peft", "accelerate", "sentencepiece", "protobuf")
               .env({"HF_HOME": "/cache/hf"}).add_local_python_source("capid"))

@app.function(image=cpu_image, cpu=4, timeout=2 * 3600)
def sim_chunk(cfg, ids):
    from capid.sim import run_chunk
    return run_chunk(cfg, ids)

@app.function(image=torch_image, cpu=4, timeout=3 * 3600, retries=1)
def rl_job(job):
    from capid.rl_tier import run_job
    return run_job(job)

def _llm(job):
    from capid.llm_tier import run_job
    r = run_job(job); hf_cache.commit(); return r

_kw = dict(image=torch_image, timeout=3 * 3600, retries=1, volumes={"/cache": hf_cache}, secrets=[hf_secret])
@app.function(gpu="L40S", **_kw)
def llm_job_L40S(job): return _llm(job)
@app.function(gpu="A100-80GB", **_kw)
def llm_job_A100(job): return _llm(job)
@app.function(gpu="H100", **_kw)
def llm_job_H100(job): return _llm(job)
LLM_FN = {"L40S": llm_job_L40S, "A100-80GB": llm_job_A100, "H100": llm_job_H100}

@app.local_entrypoint()
def main(tier: str = "llm", exp: str = "main", config: str = "configs/v3.json", out: str = ""):
    from capid.jobs import rl_jobs, llm_jobs
    cfg = json.load(open(config)); res = []
    if tier == "rl": res = [r for r in rl_job.map(rl_jobs(cfg), return_exceptions=True) if isinstance(r, dict)]
    else:
        jobs = llm_jobs(cfg, exp)
        for gpu, fn in LLM_FN.items():
            sub = [j for j in jobs if cfg["llm"]["zoo"][j["model"]]["gpu"] == gpu]
            if sub: res += [r for r in fn.map(sub, return_exceptions=True) if isinstance(r, dict)]
    path = out or f"results/{tier}_{exp}_v3.json"; json.dump(res, open(path, "w")); print(f"{len(res)} jobs ok -> {path}")
