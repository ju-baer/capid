# Deviations from PREREG_v3, final log (document date 2026-12-07)

**How to use.** Everything here was decided after looking at data unless the "When" column says *pre-launch*. Every item is exploratory in the paper and stays out of the abstract, except where the "Status" column says otherwise. I cannot see your repository history, so the Date and Commit columns are blank on purpose. Fill them with
`git log --date=short --format="%ad %h %s" -- docs configs src notebooks`
and do not back-date anything. Report this file in the appendix (Table T4).

## A. Pre-registered materials (frozen before the confirmatory launch)
`docs/PREREG_v3.md`, `docs/PREREG_v3_CONFIRMATORY.md`, `configs/v3_confirm{,_lean}.json`, `configs/v3_arith{,_lean}.json`, analysis code `src/capid/confirm.py` (frozen analyses). Fill in the commit hash and config SHA-256 printed by the notebook (`results/provenance_confirm.json`).

## B. Analysis-design changes made after seeing exploratory (pre-confirmatory) data
| # | Change | What was seen | Reason | Date | Commit | Status |
|---|---|---|---|---|---|---|
| 1 | Prediction calibration target 0.8 → 1.0 | LLM predictions flat at ≈0.80 for agents scoring 0.84–0.95 | equal-IID calibration caps predictions; kept only for the Theorem-1 demonstration (calibration is an affine reparameterisation, Lemma 0) | | | exploratory → frozen for confirmatory |
| 2 | Constant 0.25 "guess" column | format shifts overpredicted by +0.03…+0.08 | non-discriminating shifts; agents are not perfect mechanisms | | | exploratory → frozen |
| 3 | Continuous reliance, thresholds 0.1 / 0.2 / 0.3, Spearman(drop, w) | binary label split the weakest planted condition (drop 0.165–0.20) | threshold sensitivity | | | exploratory |
| 4 | Planted shortcut `posnoisy*`; matched controls `noisyctl*`, `hintearly*`; natural `nat*` | natural agents never learned position (drop 0.0) | positives and matched negatives needed | | | exploratory |
| 5 | Relative deviance statistic (D_K=3 − D_K=4) as the detector | absolute goodness-of-fit flagged 100% of agents (AUC 0.04) | the absolute test cannot separate "omitted shortcut" from "agent is not an exact mixture" | | | exploratory → frozen |
| 6 | Threshold rule: 95%-recall → max over calibration negatives → split-conformal | each rule superseded by the next; leave-family-out showed controls' scale ≠ natural agents' scale | selection on data; conformal needs a calibration set from the tested population | | | exploratory (superseded rules reported) |
| 7 | Condition expansion (12 `nat*`, 3 `posnoisy*`) | condition-level intervals too wide | tighten intervals | | | confirmatory test of #5–#6 |
| 8 | Two-stage protocol (screen on I0–I7, then P1 measurement) | 3 false positives, all natural agents with I0 − P1 = 0 | operational | | | exploratory; the confirmation quantity is also the behavioural label, so it cannot validate the screen |
| 9 | Format shifts X1–X5 and exotic G1–G5 reported as a boundary, not tested; minimum reference-spread rule (≥ 0.30) | spreads 0.09–0.23 (G), ≈ 0 (X) | shifts that do not separate mechanisms cannot test a mechanism model | | | exploratory |
| 10 | Second task family (modular arithmetic, answer-key, copy-first-operand) | generality gap | replication | | | confirmatory (frozen) |
| 11 | Conformal guard: refuse calibration sets with fewer than 1/α agents | synthetic test: smallest attainable p = 0.10 > α | statistical feasibility | | | design |
| 12 | Model-count threshold "4 of 5" → "2 of 3" | confirmatory design runs 3 models | consistency with the config | | | pre-launch |

## C. Corrections of errors made in the AI-assisted analysis workflow
| # | Error | How found | Fix | Status |
|---|---|---|---|---|
| 13 | Direction-free AUC hid a sign flip of the I0 score across control families | pooled fixed-direction AUC | fixed-direction AUCs reported | corrected |
| 14 | Noncentrality functional was Pearson-weighted; simulated deviances sat 9–10% below df+λ at every n | simulation | replaced by λ = 2n·min KL; mean within ≈1% at n ≥ 500, KS ≈ 0.03 | corrected |
| 15 | Claim "position interventions P1/P2 restore identification" | K=4 without P had lower false mech-dominance than with P; predicting P1,P2 from I0–I7 was no better with the position column | withdrawn; the omitted mechanism *column* helps ranking, a position *intervention* helps quantification (w_pos MAE 0.27 → 0.01, table family) | corrected |
| 16 | Binary "false mech-dominance" metric | a 70/30 lookup/position agent is legitimately mechanism-dominant | replaced by continuous recovery | corrected |
| 17 | First clone check used tolerance 0.02, below the evaluation noise (SE ≈ 0.02) | review of the tolerance | replaced by a tolerance sweep; at tol 0.10 natural agents form 2 clusters (Qwen, sizes 32+4) and 1 cluster (Llama) | corrected |
| 18 | Claim "false positives concentrate in undertrained/randomised conditions" | flagged agents were single seeds; same condition at another seed scored much lower (e.g. 19.5 vs 28.4; 15.9 vs 36.7) | withdrawn; flags are seed-level upper-tail outliers | corrected |
| 19 | Pearson-weighted first-order perturbation bound described as general | review while writing proofs | bound holds to first order for consistent systems; with a nonzero residual the κ²‖r‖ term appears (THEORY_NOTES T2) | corrected |

## D. Data-handling and pipeline incidents
| # | Incident | Effect | Resolution | Status |
|---|---|---|---|---|
| 20 | Exclusion logic was global across experiment sets | models failing the arithmetic gate were also dropped from table-family analyses; R3 rows silently absent | per-family exclusion; "NOT EVALUATED" rows made visible; fixed before any R3 value was read | corrected |
| 21 | Arithmetic quantification (R4) ran outside the exclusion rule | contaminated `mech` column | superseded after the retune | superseded |
| 22 | Arithmetic `mech` references failed the gate (I0 0.843 / 0.811) and purity (I0 − P1 = 0.156) | undertrained arithmetic | one-time retune 300 → 800 SFT steps on the `mech` references only; learned agents unchanged. The Qwen-3B arithmetic learned agents had already appeared in a (contaminated) R4 output before the retune, so the pre-committed condition "before any learned agent is analysed" was only partly met | disclosed |
| 23 | Llama-3.2-3B detector calibrated on its own natural agents with the default `calib_max_seed` (12) | all old-condition natural agents consumed by calibration; that test set empty | reported as "not evaluable"; criterion patch returns null for an empty set | disclosed |
| 24 | Llama-3.2-3B records appended three times in an interactive session | tripled agent counts; an apparent R3 FAIL computed on tripled data at an unlucky profile draw (4/36) | deduplication by record identity; rebuild-from-cache cell with an assertion | corrected |
| 25 | Verdict printed from stale session variables (`DET_T`) after the records were fixed | identical verdicts across re-runs | rebuild-from-cache cell recomputes every downstream variable; staleness guards | corrected |
| 26 | Evaluation prompts share one random generator with training | agents with equal training length and seed are scored on identical prompts, across models; cross-model independence overstated; same-seed perfect-lookup agents have identical p_true | disclosed as a limitation; fix for future runs: per-spec evaluation generators independent of training | limitation |
| 27 | Profile-draw sweep (12 draws) of the frozen detector | natural flag rate 4.9% (Llama, on tripled copies) and 5.6% (Qwen); all position agents flagged in every draw | exploratory robustness table only; the default draw is the frozen result | exploratory |

## E. Exploratory additions after the confirmatory result
| # | Analysis | Result | Status |
|---|---|---|---|
| 28 | Arithmetic: RL position agents collapsed to the base-rate prior (I0 ≈ 0.80, drop ≤ 0.03); natural class bimodal (prior-collapsed vs converged lookup) | R3 arithmetic not evaluable (recall defined on agents that never acquired the shortcut) | finding |
| 29 | Arithmetic SFT-mixture agents (3 levels × 3 seeds, Qwen-3B), planted reliance | drops 0.167 / 0.455 / 0.693; statistic 30.9 / 81.2 / 159.7; Spearman 0.917 (n = 9); I0 inside the natural I0 band, so a score threshold cannot separate them | exploratory |
| 30 | Arithmetic calibrated on all natural agents (48; min attainable p = 0.02) | sftmix: 8/9 flagged (CI 0.52–1.00); natural LOCO false positives 2/48 (nat80_0.75 seed 13: 26.1; rho0.8 seed 13: 19.8) | exploratory |
| 31 | Arithmetic calibration pool of the frozen analysis (seeds 10–12, 24 agents, max statistic 0.89, mostly 0) is not representative of the natural test population (median 0, 90th percentile 1.5, max 26.1) | exchangeability fails; conformal guarantee void for that test | explains R3 arithmetic FAIL |
| 32 | `sftmix*` conditions counted as "position" in `frozen_detector` grouping | only for the exploratory analysis | exploratory |

## F. Outcome of the pre-registered confirmatory criteria (as run)
| Criterion | Result | Note |
|---|---|---|
| R1 prediction, table family | PASS | 3/3 models within the 0.03 margin of the fitted ridge; interval below IID score in all three |
| R2 prediction, arithmetic family | PASS | 3/3 (after the `mech` retune) |
| R3 detector, table family | PASS | Qwen-3B passes both test sets; Llama-3.2-3B passes "new conditions" (1/12 flagged); its "new seeds, old conditions" natural set is empty (not evaluable) |
| R3 detector, arithmetic family | FAIL | recall defined on agents that did not acquire the shortcut; calibration pool unrepresentative (rows 28, 31) |
| R4 quantification, table family | PASS | w_pos MAE 0.268 → 0.012 (Qwen), 0.273 → 0.009 (Llama) |
| R4 quantification, arithmetic | PASS (vacuous) | proxy ≈ 0 because no agent used the shortcut; not evidence |
| R5 calibration gate | PASS | after the `mech` retune (row 22) |
| R7a noncentral deviance | PASS | max relative error 0.018 |
| R7b adaptive Le Cam | PASS | holds in the non-trivial regime |
8 of 9 rows pass; report the failure, the vacuous pass and the not-evaluable cells in the main text.

## G. AI-assistance disclosure log (for the venue's AI-use statement; confirm what the venue requires)
Contributions made with an AI assistant during this project: problem refinement (mixture estimand), the identifiability criterion and its proof sketch, the anytime-valid region, the intervention-design competitors, experiment design (tiers, references-by-construction, matched controls, shift families), code (inference, design, simulation, PPO, LLM tier, notebooks, analysis modules), statistical analysis choices (conformal screening, intervals), and drafts of planning documents. Errors caught in that workflow are listed in section C. Decide with the organisers how this must be disclosed and what text/ideas must be authored independently.

## H. Limitations implied by this log (carry into the paper)
Planted (not natural) shortcut; one latent structure rendered twice; natural class effectively 1–2 behaviours in the table family and bimodal in arithmetic; shared evaluation prompts across models; wide condition-level intervals; detector needs a calibration set from the tested population; arithmetic detector not validated under the pre-registered protocol.