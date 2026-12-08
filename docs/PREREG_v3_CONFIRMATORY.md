# Frozen confirmatory protocol (commit this file and the configs BEFORE launching; nothing below may change afterwards)

## Data
* Configs: `configs/v3_confirm{,_lean}.json` (table family) and `configs/v3_arith{,_lean}.json` (arithmetic family). Record `git rev-parse --short HEAD` and the config SHA-256 printed by the notebook.
* Reference seeds 10–15 (fit 10–13, held-out 14–15), learned-agent seeds 10+ (table, full 10–12; lean 10–12; arithmetic lean 10–13). All disjoint from every earlier seed.
* Calibration set for the detector: table family = all earlier natural agents (previous seeds/conditions) **re-profiled under the new reference matrix**; arithmetic family = its own natural agents with seed ≤ `calib_max_seed`. Test set = new seeds of old conditions and wholly new conditions listed in `frozen.new_*_conditions`.
* No additional seeds or conditions after the first analysis. A crashed job is rerun once with the same seed; every crash is reported.

## Frozen analysis
* Reference matrix: mean over fit seeds; calibration target 1.0 (no equal-IID mixing); constant 0.25 guess column appended; linear link; **no link selection**; 200 episodes per valid intervention; delta/alpha = 0.05.
* Detector statistic: deviance(K=3: mech, short, prior) − deviance(K=4: + pos) on I0–I7 only; split-conformal p-value against the calibration statistics; flag if p ≤ 0.05; two-stage confirmation if I0 − P1 > 0.1 (reported separately; descriptive).
* Position quantification: w_pos from K=4 with I0–I7 + P2 (P1 held out) against the proxy (I0 − P1)/(I0 − P1 of the pos reference).
* Prediction: spanned shifts H1–H6 (tested), exotic shifts G/X (reported). Fitted competitor = stacked multi-shift ridge (leave-one-condition-out), unchanged from v3.
* Uncertainty: cluster bootstrap over agents (prediction), Clopper–Pearson (rates).

## Criteria (all reported, pass or fail)
| ID | Criterion |
|---|---|
| R1 | Table family: spanned-shift RMSE of CAPID ≤ ridge + 0.03 in ≥ 2 of 3 models, and CAPID's interval lies entirely below the IID-score interval in every model |
| R2 | Same for the arithmetic family |
| R3 | Detector, both families: recall ≥ 0.9 and false-positive rate ≤ 0.1 at BOTH agent and condition level, separately for (a) new seeds of old conditions and (b) new conditions |
| R4 | w_pos MAE < 0.05 with P2 in the battery, every model (the I0–I7-only value is reported for contrast) |
| R5 | Calibration gate (mech: I0≥.85, I1≥.80, I4≥.80; short: I0≥.85, I1≤.30; prior: I0≥.75, I4≤.35; pos: I0≥.85, P1≤.30) passes for every reference of a model-family, otherwise that model-family is excluded from R1–R4 and reported |
| R6 | Controlled-simulation criteria Q2, Q3 of PREREG_v3 (unchanged) |
| R7 | Theory checks: (a) mean deviance of a K=3 fit to an omitted-mechanism agent within 5% of df + 2n·minKL at n ≥ 500; (b) adaptive Le Cam bound holds with expected KL in the non-trivial regime (bound > 0.2) |

## Pre-committed interpretation
* R1/R2 fail in a family → the paper states that label-free prediction does not replicate there. No link or column changes afterwards.
* R3 fails only at condition level (few conditions) → report the interval and say the evidence is consistent with, but does not establish, the claimed rate.
* R3 recall passes but FPR fails → the detector is described as a ranking statistic, not a test.
* If the arithmetic reference `mech` fails R5 (the model cannot learn the arithmetic), raise `sft_steps_arith` **once, before any learned agent is analysed**, log it as a deviation, and rerun the references only.
* Anything not listed here is exploratory and labelled so.
