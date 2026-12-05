# CAPID — certifying what an RL / LLM agent has learned

Estimate an agent's **capability mixture** (mechanism / shortcut / prior) from behaviour under *valid* interventions, with an exact identifiability
criterion, anytime-valid certify-or-abstain inference, and validity-constrained, cost-aware intervention design.

```
src/capid/   spec.py (latent task, interventions, validity) inference.py (grid posterior, linear/logit links, LR + anytime regions)
             design.py (EIG / A-opt / targeted / uncertainty / random) theory.py (rank criterion, sigma_min, Le Cam, perturbation)
             sim.py (Tier 1) toy_rl.py (Tier 0) gridworld.py + ppo.py + rl_tier.py (Tier 2) llm_tier.py (Tier 3) analysis.py stats.py jobs.py
modal_app.py  Modal functions: sim_chunk (CPU), rl_job (CPU), llm_job (GPU)
notebooks/capid_experiments.ipynb   the only thing you need to run
configs/      default.json (paper-scale) smoke.json (minutes, pennies)      docs/PREREG_v2.md      tests/
```

## Run it (VS Code + Modal)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
modal setup                          # link your Modal account (uses your credits)
```
Open `notebooks/capid_experiments.ipynb`, pick the `.venv` kernel, set `SMOKE = True` in the first code cell, **Run All**. When that works end to end, set `SMOKE = False`.
Cells cache to `results/*.json` (delete a file to re-run it). Long jobs can also run detached: `modal run modal_app.py --tier llm --config configs/default.json`.
GPU type: `export CAPID_GPU=L4` (cheaper) or `A100` before starting VS Code.

## Honest status
* **Verified here:** the whole CPU stack (Tier 0/1, theory checks, analysis, notebook local cells) and 8 unit tests (`python -m pytest tests` ).
* **NOT verified here (no GPU/network/torch in my sandbox):** PPO (`ppo.py`), the LLM tier (`llm_tier.py`) and `modal_app.py` were written carefully and compile, but have never been executed.
  Expect to fix small things on first contact (Modal API names, tokenizer details, learning rates). That is what `SMOKE` and the two calibration cells are for:
  they check that references actually learn (train-IID >= 0.85) and that `short` collapses under reversal / `prior` under base-rate flip *before* you spend real credits.
* If `modal` raises about `add_local_python_source` or `max_containers`, upgrade (`pip install -U modal`); older versions used different names.
* Cost guide (A10G ~ $1.1/h): full LLM tier = 2 models x (18 refs + 35 agents) jobs, each a few GPU-minutes => roughly $8-20. Tier 2 is CPU, about $1-3.

## Known limitations to state in the paper
Linear/logit mixture models are assumptions (tested by the goodness-of-fit check, not proven); references are constructed by the experimenter; "mechanism" is behavioural;
the gridworld is small (5x5, 2-step navigation; `size` is configurable); the LLM task is a closed-set 4-way lookup; T3 is proved only for fixed designs (adaptive extension is open); T4 is a conjecture.
