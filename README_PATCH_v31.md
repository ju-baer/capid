# CAPID v3.1 patch (apply on top of v3)
Overwrites: src/capid/{llm_tier,jobs,paperfigs}.py. **llm_tier.py already contains the four condition lines you added by hand (posnoisy*, noisyctl*, hintearly*, nat*)** — it replaces your edited copy; diff first if you changed anything else.
New: src/capid/{audit,theory_checks,confirm}.py, configs/{v3_confirm,v3_confirm_lean,v3_arith,v3_arith_lean}.json, docs/{PREREG_v3_DEVIATIONS,PREREG_v3_CONFIRMATORY,THEORY_NOTES,PAPER_SKELETON}.md, notebooks/capid_confirm_and_paper.ipynb, tests/test_v31.py.
Windows: `Expand-Archive capid_v31_patch.zip -DestinationPath capid -Force`, then `python -m pytest tests`.
Order: (1) tests (2) commit docs+configs (3) notebook: LEAN=True, CONFIRM_SPEND=False to read the planner (4) CONFIRM_SPEND=True (5) calibration gate (6) frozen analyses (7) exports.
Not run here: all GPU/Modal parts (arithmetic references may need `sft_steps_arith` raised once, before analysis; see PREREG_v3_CONFIRMATORY).
