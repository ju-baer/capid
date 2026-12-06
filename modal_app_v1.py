"""Modal app. Import from the notebook (`from modal_app import app, rl_job, llm_job, sim_chunk`) or run long jobs from a terminal:
     modal run modal_app.py --tier rl  --config configs/default.json
     modal run modal_app.py --tier llm --config configs/default.json
Auth once:  modal setup   (or: modal token new)        GPU type:  export CAPID_GPU=A10G | L4 | A100 | T4
"""
import os, json, modal

GPU = os.environ.get("CAPID_GPU", "A10G")
app = modal.App("capid")
hf_cache = modal.Volume.from_name("capid-hf-cache", create_if_missing=True)

cpu_image = (modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "scipy", "pandas")
             .add_local_python_source("capid"))
torch_image = (modal.Image.debian_slim(python_version="3.11")
               .pip_install("numpy", "scipy", "pandas", "torch", "transformers", "peft", "accelerate")
               .env({"HF_HOME": "/cache/hf"}).add_local_python_source("capid"))

@app.function(image=cpu_image, cpu=4, timeout=2 * 3600)
def sim_chunk(cfg, ids):
    from capid.sim import run_chunk
    return run_chunk(cfg, ids)

@app.function(image=torch_image, cpu=4, timeout=3 * 3600, retries=1)            # tiny MLPs: CPU is faster per $ than GPU here
def rl_job(job):
    from capid.rl_tier import run_job
    return run_job(job)

@app.function(image=torch_image, gpu=GPU, timeout=2 * 3600, retries=1, volumes={"/cache": hf_cache})
def llm_job(job):
    from capid.llm_tier import run_job
    r = run_job(job); hf_cache.commit(); return r

@app.local_entrypoint()
def main(tier: str = "rl", config: str = "configs/default.json", out: str = ""):
    from capid.jobs import rl_jobs, llm_jobs
    cfg = json.load(open(config)); jobs = rl_jobs(cfg) if tier == "rl" else llm_jobs(cfg); fn = rl_job if tier == "rl" else llm_job
    res = [r for r in fn.map(jobs, return_exceptions=True) if isinstance(r, dict)]
    path = out or f"results/{tier}_records.json"; json.dump(res, open(path, "w")); print(f"{len(res)}/{len(jobs)} jobs ok -> {path}")
