# Paper skeleton — structure, evidence map, figures and tables (no manuscript prose)
You write the text. Every claim below has an evidence pointer; any number in the paper must come from `results/tables/*.csv` (regenerate; the "numbers sheet" is only a pointer to what your logs showed).

## 1. Claims, strength, and what NOT to claim
| ID | Claim | Evidence | Strength | Do not claim |
|---|---|---|---|---|
| C1 | A behavioural battery identifies a capability mixture iff the mechanism columns are affinely independent on it; IID evaluation identifies nothing under equal-IID calibration | T1, identified-set figure (F2) | proven | "understanding" of the agent |
| C2 | Anytime-valid certificates (certify / abstain), robust to estimated references | T4; optional-stopping miscoverage 0/300; robust-region table | proven + simulated | coverage for unknown shortcuts |
| C3 | Omitted shortcuts are absorbed: a 3-mechanism battery certified every position-reliant agent mechanism-dominant; detectability is governed by the battery (audit) | T5a–c; audit table (residual 0.002 → 0.466; λ) ; E5 | proven + 2 task families | that it occurs naturally (planted shortcut) |
| C4 | A relative statistic ranks the omitted mechanism (AUC 1.0 vs matched/natural negatives); with conformal calibration the natural false-positive rate is low (3/66 agents, 1/17 conditions earlier; confirmatory TBD) | E5, R3 | empirical, wide condition-level intervals | a calibrated error rate; generality |
| C5 | Quantifying reliance needs an intervention on the shortcut (w_pos MAE 0.30 → 0.01) | T6, R4 | empirical | that interventions are needed for *ranking* |
| C6 | Label-free prediction of structural shifts that separate mechanisms is non-inferior to a fitted regression (and far better than IID score) in RL and LLM tiers; no advantage on shifts that do not separate mechanisms; fitted regression catches up with 8–32 labelled agents | E4, R1/R2 | empirical, boundary stated | superiority over fitted models in general |
| C7 | Design: targeted/EIG/c-optimal comparison | E1 | descriptive | an algorithmic contribution (static c-optimal ties; EIG better on L1) |
| C8 | Scale/spurious-reward profile | E6 | descriptive | anything causal about scale (3B≈7B on this task) |

## 2. Numbers sheet (from your logs — regenerate before use)
* Controlled (300 trials): targeted vs EIG dMAE −0.018 (p_holm .001) but dL1 +0.052 (EIG better); vs seq c-opt −0.034; vs static c-opt −0.003 (p .78); cost to MAE ≤0.08: 120 vs 320 (random); optional-stopping miscoverage 0.0; fixed-n LR coverage 0.933; boundary-truth risk 0.000 at coverage 0.055.
* RL gridworld (108 agents): spanned RMSE CAPID 0.100 [0.071, 0.128] vs ridge 0.043, IID 0.379, mean-diagnostic 0.199; exotic 0.190 vs ridge 0.161, IID 0.349; reference spread G1–G4 0.09–0.20 vs H 0.40–0.83; ridge matches CAPID at 8 labelled agents.
* LLM table family (5 models, guess column, target 1.0): spanned CAPID 0.022–0.034 vs ridge 0.025–0.098 vs IID 0.358–0.382; exotic ≈ IID (0.042–0.064 vs 0.027–0.065).
* Exp U (Qwen-3B/7B, 48 agents each, 13–15 reliant): sigma_min K3 0.585, K4 w/o P 0.266, K4 + P 0.525; K3 mech-dominant for 100% of reliant and non-reliant agents; K4-no-P: 0% / 86–91%; w_pos MAE vs proxy 0.297/0.323 → 0.010/0.012; relative deviance AUC 1.0 vs matched controls and natural agents (pooled, fixed direction); I0 score AUC 0.53/0.48 pooled; conformal leave-one-condition-out natural 1/30 per model, position 18/18; expansion 3/36 agents, 1/12 conditions, position 9/9; combined LOCO 3/66 [0.9%, 12.7%], 1/17 [0.1%, 28.7%]; two-stage: 0/66 natural confirmed, 27/27 position (26/27 at 0.1 for 7B).
* Noncentral deviance check: mean within ≈1% at n ≥ 500; adaptive Le Cam holds in 3/3 non-trivial settings.

## 3. Section plan (IJCAI: 7 pages + 2 references; a 9-page venue gets the appendix moves in brackets)
| Section | Pages | Must contain | Evidence |
|---|---|---|---|
| Introduction | 0.8 | the evaluation gap (score ≠ capability), the three contributions, the headline result (C3) | F1 |
| Related work | 0.6 | shortcut learning/goal misgeneralisation; spurious-reward RLVR; partial identification & mixture identifiability; optimal design & transductive best-arm identification; anytime-valid inference; behavioural vs mechanistic evaluation (causal abstraction) — with a search log | audit checklist |
| Formulation | 1.0 | latent task, valid interventions (θ preserved + oracle solvability), mixture estimand, linear link, hypothesis family and its role | F1 |
| Identifiability theory | 1.5 | T1, T2, battery audit definition; T3 [proof to appendix] | F2, F3 |
| Certification and misspecification | 1.0 | T4 (+ estimated A), T5a–d, conformal screening protocol | F4, F6 |
| Experimental protocol | 0.7 | tiers, references-by-construction, calibration gate, interventions, held-out families, pre-registration, deviations | T2, T4 |
| Results | 1.3 | C3 (lead), C2/C4, C5, C6 (with boundary), second task family replication | F3–F7, T1, T3 |
| Limitations | 0.4 | planted shortcut; one latent structure; detector needs a matched calibration set; fitted models catch up; near-identical Qwen models | — |
Appendix: proofs T1–T5; design competitors (E1); validity ablation; overlap ablation; scale/spurious-reward (E6); prompts for both families; hyper-parameters; per-model tables; full verdict tables; compute and seeds.

## 4. Figures and tables (generator → data)
| ID | Content | Generator | Data |
|---|---|---|---|
| F1 | schematic: latent structure, references, interventions, certificate | draw by hand | — |
| F2 | identified-set shrinkage on the simplex | v2 notebook §2 (`fig_identified_set`) | A matrix |
| F3 | battery audit: relative residual and predicted power vs battery | `PF.fig_battery_audit(AUD)` | `battery_audit.csv` |
| F4 | anytime-valid coverage vs cost; risk–coverage on boundary truths | `PF.fig_certificates(CERT, RC)` | `certificates_v3.csv`, `e2_risk_coverage.csv` |
| F5 | prediction RMSE by family (spanned/exotic), CAPID vs IID vs ridge, both task families | `PF.fig_prediction` | `confirm_pred_*.csv` |
| F6 | detector statistic by condition with threshold; conformal results table beside it | `PF.fig_detector` | `confirm_detector_*.csv` |
| F7 | quantification MAE with/without a position intervention | `PF.fig_quantification` | `confirm_quant_*.csv` |
| F8 (app.) | design competitors; overlap/sigma_min; scale and spurious-reward | addendum notebook E1/E3/E6 | `e1_*.csv`, `e6_scale_spurious.csv` |
| T1 | pre-registered verdicts (all rows) | `prereg_v3_confirmatory_verdict.*` | — |
| T2 | model zoo + calibration gate | `confirm_calibration_gate.csv` | — |
| T3 | detector summary with Clopper–Pearson intervals (agent and condition level) | `confirm_detector_*.csv` | — |
| T4 | deviations log | `docs/PREREG_v3_DEVIATIONS.md` | — |
| T5 | theory verification (noncentral deviance, adaptive Le Cam) | `theory_*.csv` | — |

## 5. Abstract slots (fill each with ONE sentence you write)
(1) the problem; (2) why score and standard OOD tests cannot answer it (C1); (3) what the method outputs (certify/abstain); (4) the theory result; (5) the omitted-shortcut result with the number; (6) the detector and what it needs; (7) boundary or limitation in one clause.

## 6. Reviewer attacks → where the answer is
"Just regression on OOD scores?" F5 + label-budget table (state the catch-up). "Just c-optimal design?" Appendix E1 (say so). "Toy tasks?" two renderings × 3–5 models × RL gridworld; limitation stated. "Planted shortcut?" limitation + natural-agent controls + frozen replication. "Detector is score in disguise?" pooled fixed-direction AUC (I0 score 0.5, detector 1.0). "No calibrated null?" conformal, and the statement of what it assumes. "Anytime validity with estimated A?" T4 + robust-region table. "Circular references?" references by training distribution, held-out reference seeds, omitted nuisance never seen by the references. "Mechanism claims?" behavioural only.

## 7. Submission checklist
Anonymised repo and config hashes; seeds and compute (GPU types, hours); pre-registration and deviations in the appendix; IJCAI AI-use disclosure and policy compliance (confirm with the organisers what applies to this project); reproducibility statement (one notebook, caches, Modal); ethics note (no human data); limitations section present; every number traceable to a CSV; all failed criteria reported.

## 8. Writing workflow that keeps the paper yours
Write the claim sentences first (C1–C8, one sentence each, with a number); then caption F3–F7; then the theory statements; then the protocol; then the introduction last. Cut order if over length: C8 → E1 → overlap ablation → T5d proof → second-family detail (keep its headline number).
