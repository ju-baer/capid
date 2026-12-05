# Pre-registration v2 (written before any Tier-2/Tier-3 run)

**History.** v1 (single-notebook toy study) had six criteria; five passed, C6 failed: a *fitted* multi-shift regression beat the zero-fit
mixture prediction on held-out shifts, and the goodness-of-fit test flagged almost every REINFORCE agent (the linear-mixture model is misspecified for logit-additive policies).
v2 does not delete that result. It (a) adds a logit-additive mixing link selected on *diagnostic data only*, (b) adds a stronger *unfitted* baseline
(mean diagnostic score), (c) replaces "beats the fitted regression" by a non-inferiority margin, and (d) adds anytime-valid certificates.
All v1 numbers stay in the paper's appendix.

## Fixed analysis choices
* Reference seeds 0-3 estimate A_hat; seeds 4-5 are held out for exact-mixture agents. Learned-agent seeds are disjoint from reference seeds.
* IID calibration: reference columns are mixed with uniform guessing to a common IID score of 0.8 (q <= 1; if a reference cannot reach 0.8 this is reported).
* Diagnostic design: the 8 valid interventions I0-I7, n_diag = 200 episodes each. Held-out shifts H1-H6 are never used for fitting or link selection.
* Link (linear vs logit) chosen by deviance on diagnostic data. delta = 0.05. Primary region = anytime-valid.
* Statistics: cluster bootstrap over agents; paired permutation + Holm over the 6 baselines; all effect sizes and CIs reported.

## Criteria (all reported, pass or fail)
| ID | Criterion |
|---|---|
| P1a/b | Controlled mixtures, cost 480: accuracy among declared certificates >= 0.90; false-certification rate <= 0.05 |
| P2a | Targeted design reaches MAE <= 0.08 at >= 20% lower cost than random |
| P2b/c | Targeted beats EIG and beats uncertainty sampling at cost 240 (Holm p < 0.05). **If P2b fails, the paper must not claim an algorithmic advance over EIG**; the contribution becomes the identifiability criterion, validity constraint and certificates. |
| P3 | Anytime-valid region: miscoverage under optional stopping <= delta + 0.02 |
| P4 | Fixed-n LR region coverage >= 0.93 at cost 480 |
| P5 (per tier) | CAPID (selected link) has lower pooled RMSE than every *unfitted* baseline; RMSE within 0.03 of the fitted LOCO ridge; Spearman CI above 0 |
| P6 (RL, LLM) | Exact mixtures of held-out reference seeds: MAE(w_mech) <= 0.10 |

## Pre-committed interpretation
* P5 fails in a tier -> report as a limitation of the mixture model for that agent class; do not tune links or held-out shifts post hoc.
* GOF flag rate > 50% for the selected link -> the paper must say the mixture model is misspecified for that tier.
* Any reference with train-IID < 0.85 -> that tier's calibration is invalid; fix training budget and re-run all of the tier, do not cherry-pick seeds.
