# CAPID v3 patch — how to apply
Unzip over the repo root (same relative paths). **Overwritten:** src/capid/{inference,design,sim,gridworld,rl_tier,llm_tier,jobs}.py, modal_app.py.
**New:** src/capid/{design_v3,riskcov,robust,generalization,analysis_v3}.py, configs/{v3,v3_smoke}.json, docs/{PREREG_v3,PAPER_BLUEPRINT}.md, notebooks/capid_v3_addendum.ipynb, tests/test_v3.py.
Old v2 records are not compatible with the new eval keys (RL G*, LLM X*/P*): re-run those tiers under v3 (`results/*_v3*.json`). v2 controlled results remain valid.
Modal: the HF integration must expose HF_TOKEN in a secret; set `export CAPID_HF_SECRET=<your secret name>` if it is not `huggingface-secret`. Accept the licence on the HF page of each gated model (Llama, Gemma) with the same account.
Order: 1) tests `python -m pytest tests`  2) addendum notebook with SMOKE=True, CONFIRM_SPEND=True on configs/v3_smoke.json  3) calibration  4) freeze PREREG_v3  5) full run.
