# Paper skeleton (final): idea, claims, structure, figures, tables, appendix, checklists
This is a structure and evidence map, not manuscript text. Every number below is from your logs; regenerate each from `results/tables/*.csv` before it enters the paper. Claim IDs (C1…) are used throughout.

## 0. The idea in one frame (use as the spine of every section)
* **Problem.** A score (or a standard OOD test) cannot tell whether an RL/LLM agent acquired a task mechanism, amplified a prior, or exploits a shortcut.
* **Object.** A *capability mixture* w over reference mechanisms, defined behaviourally by a battery of *valid* interventions (they change nuisance structure ψ, never the task rule θ, and keep the task oracle-solvable).
* **Three results.** (i) an exact criterion for when a battery identifies w (and a measurable audit of how visible an omitted mechanism is to it); (ii) certify-or-abstain inference with anytime-valid regions (valid for exact mixtures) and a nested-model statistic that ranks an omitted shortcut for learned agents; (iii) label-free prediction of structural shifts that separate mechanisms.
* **Headline empirical finding.** A fixed battery can silently absorb an unmodelled shortcut: with a 3-mechanism model every position-reliant agent was certified mechanism-dominant (1.0, and non-reliant agents too); detectability is a property of the battery (audit: relative residual 0.002 on I0–I5, 0.15 on I0–I7, 0.37–0.46 with position interventions); the omitted column plus a relative test restore ranking; quantifying the weight needs an intervention on the shortcut.
* **What the paper is not.** Not a new design algorithm (static c-optimal design ties it); not a claim about internal computation; not a claim about natural shortcuts (the shortcut is planted).

## 1. Claims, strength, evidence, and what NOT to claim
| ID | Claim | Strength | Evidence (file) | Do not claim |
|---|---|---|---|---|
| C1 | A battery identifies a mixture iff the mechanism columns are affinely independent on it; equal-IID evaluation identifies nothing | proven (T1) | identified-set figure; tests | "understanding" |
| C2 | Anytime-valid certify/abstain regions, robust to an estimated reference matrix | proven for exact mixtures (T4) + simulated: optional-stopping miscoverage 0/300; fixed-n LR coverage 0.933 | `controlled_v3_300.json`, `e3_robust_region.csv` | coverage for learned agents or unmodelled mechanisms |
| C3 | An omitted shortcut is absorbed by an incomplete model, and detectability is governed by the battery | proven (T5) + measured (audit residuals/λ) + K=3 certified 100% of agents mechanism-dominant | `battery_audit.csv`, `e5_unmodelled_shortcut.csv` | that it occurs naturally |
| C4 | The relative statistic ranks planted shortcut reliance (table family: 30/30 position agents flagged incl. 11 mixed agents with drops 0.115–0.317); AUC 1.0 vs matched and natural negatives; pooled score AUC 0.53/0.48 | empirical | `confirm_detector_table_*.csv`, exploratory CSVs | a calibrated error rate; natural diversity; the arithmetic family under the pre-registered protocol |
| C5 | Natural false positives under split-conformal calibration: 3/48 flagged (6.3%, CI 1.3–17.2%), 0/48 confirmed after P1; flags are seed-level outliers | empirical, wide intervals | same + exploratory | "controlled at 5%" |
| C6 | Quantifying the omitted weight needs an intervention on the shortcut (table family: MAE 0.268 → 0.012 Qwen, 0.273 → 0.009 Llama) | empirical, 2 models, **not replicated in arithmetic** | `confirm_quant_table.csv` | generality; a σ_min explanation of the magnitude |
| C7 | Label-free prediction of spanned shifts: within 0.03 of a fitted ridge and far better than IID score in 2 families × 3 models; exotic shifts tie IID | empirical, pre-registered, replicated | `confirm_pred_*.csv` | superiority over fitted models; value on non-separating shifts |
| C8 | A fitted regression catches CAPID with 8–32 labelled agents on pooled shifts | empirical | `e4_*` label-budget tables | hide it |
| C9 | Design comparison: targeted ≈ static c-optimal; EIG better on full-mixture L1 | empirical | `e1_*.csv` | an algorithmic contribution |
| C10 | Scale/spurious-reward profile | descriptive | `e6_scale_spurious.csv` | causal statements about scale (3B ≈ 7B; shared evaluation prompts) |

## 2. Results sheet (final numbers from your logs)
* **Controlled simulation (300 trials, exact mixtures).** vs EIG: ΔMAE −0.0178 (Holm p = 0.001) but ΔL1 +0.0516 (EIG better); vs seq. c-opt −0.0343; vs static c-opt −0.0031 (p = 0.778). Cost to MAE ≤ 0.08: 120 (targeted) vs 320 (random). Accuracy among declared 1.0, false certification 0.0 at cost 480. Boundary truths: risk 0.000 at coverage 0.055 (δ = 0.05). Robust-region coverage 1.0 for n_ref ≥ 1000.
* **RL gridworld (108 agents; exploratory E4).** Spanned: CAPID 0.100 [0.071, 0.128] vs ridge 0.043, IID 0.379, mean-diagnostic 0.199. Exotic: CAPID 0.190 vs ridge 0.161, IID 0.349. Reference spread G1–G4 0.09–0.20 vs H 0.40–0.83. GOF flag 0.33. Ridge matches CAPID at 8 labelled agents.
* **Confirmatory prediction (spanned).** Table: Qwen-3B 0.036 [0.023, 0.050] (ridge 0.053, IID 0.376); Llama-8B 0.025 [0.021, 0.030] (ridge 0.114, IID 0.370); Llama-3.2-3B 0.023 [0.020, 0.026] (ridge 0.024, IID 0.417). Arithmetic: Llama-8B 0.024 [0.021, 0.027] (ridge 0.026, IID 0.496); two further models in the CSV. Exotic ≈ IID (e.g. 0.053 vs 0.055).
* **Detector (table family).** Qwen-3B: new seeds/old conditions natural 2/24 (8.3%, CI 1.0–27.0%), position 9/9; new conditions natural 0/12, position 6/6. Llama-3.2-3B: new conditions natural 1/12 (CI 0.2–38.5%), position 6/6 and 9/9; old-conditions natural set empty (not evaluable). Position 30/30 (lower bound 88.4%), mixed 11/11 (71.5%). Natural 3/48, confirmed after P1 0/48 (upper 7.4%). Natural class: 2 behavioural clusters (Qwen) and 1 (Llama) at tolerance 0.10.
* **Quantification.** Table: 0.268 → 0.012 (Qwen), 0.273 → 0.009 (Llama). σ_min 0.26 → 0.525. Arithmetic: not interpretable.
* **Audit.** Relative residual of the position column: 0.002 (I0–I5), 0.151 (I0–I7), 0.462 (+P1,P2); λ 122.8 → 1094.7; identical in both families by construction.
* **Theory checks.** Noncentral deviance max relative error 0.018 (n ≥ 500); adaptive Le Cam holds in all three non-trivial budgets.
* **Arithmetic exploratory.** RL position agents collapsed to the prior (drop ≤ 0.03). SFT-mixture agents: drops 0.167/0.455/0.693 → statistic 30.9/81.2/159.7 (Spearman 0.917, n = 9); all-natural calibration (48 agents): 8/9 detected, LOCO natural false positives 2/48.
* **Pre-registered verdict:** 8 of 9 criteria pass; arithmetic R3 fails (not evaluable); arithmetic R4 passes vacuously; Llama's old-condition natural set not evaluable.

## 3. Structure with page budget (IJCAI 7 pages + 2 references; the 9-page variant moves the bracketed parts back in)
| Section | Pages | Purpose | Must contain | Claims | Figure/Table |
|---|---|---|---|---|---|
| 1 Introduction | 0.8 | the gap; why a score is not capability; three contributions; headline finding | one concrete example of two agents with equal score and different mechanisms; the C3 number | C1, C3 | F1 |
| 2 Related work | 0.6 | position against: shortcut/goal-misgeneralisation; spurious rewards in RLVR; partial identification and mixture identifiability; optimal design / transductive best-arm identification; anytime-valid inference; behavioural vs mechanistic evaluation | a search log; the estimand-difference table vs counterfactual credit | — | T (estimand table) |
| 3 Formulation | 1.0 | latent task (c, c_obs, s, pos); valid interventions; mixture estimand; hypothesis family; references by construction; calibration (Lemma 0) | definition of validity (θ preserved, oracle-solvable) and of a battery | — | F1 |
| 4 Identifiability | 1.5 | T1, T2; battery audit definition; T5c | proof sketches; the audit definition and numbers | C1, C3 | F2, F3 |
| 5 Certification and misspecification | 1.0 | T4 (+ estimated A); what it does not cover; T5a–b; the nested statistic; split-conformal screening (T7) | explicit scope statement of T4 | C2, C4 | F4, F6 |
| 6 Protocol | 0.7 | tiers, models, calibration gate, held-out families, pre-registration, deviations | gate thresholds; seeds; compute | — | T2, T4 |
| 7 Results | 1.3 | (a) absorption and audit (lead); (b) detector; (c) quantification; (d) prediction and its boundary; (e) second family; (f) pre-registered verdict | the failures and "not evaluable" cells in the main text | C3–C8 | F3–F7, T1, T3 |
| 8 Limitations and conclusion | 0.4 | §9 below | — | — | — |
[Appendix: proofs; design competitors (C9); validity ablation; overlap/conditioning; scale and spurious reward; prompts; hyper-parameters; per-model tables; deviations; compute.]

## 4. Figures (what each must show, data source)
| ID | Show | Panels / axes | Data | The reader should take away |
|---|---|---|---|---|
| F1 | pipeline schematic | latent variables → references → valid interventions → mixture → certificate/abstain | hand drawn | the estimand and the output types |
| F2 | identified-set shrinkage | simplex, red = consistent with the truth, designs {I0}, {I0,I1}, {I0,I1,I4}, all valid | v2 notebook §2 | IID evaluation cannot shrink the set |
| F3 | battery audit | A: relative residual vs battery; B: predicted detection power (λ) | `battery_audit.csv` | the same omitted mechanism is invisible on one battery and detectable on another |
| F4 | certificates | A: anytime coverage vs cost; B: risk–coverage on boundary truths | `certificates_v3.csv`, `e2_risk_coverage.csv` | valid, conservative, abstains honestly |
| F5 | prediction | RMSE bars with 95% CIs: IID, ridge, CAPID; spanned vs exotic; both families × models | `confirm_pred_*.csv` | works where shifts separate mechanisms; ties IID where they do not |
| F6 | detector | statistic by condition (log scale) with the conformal threshold; position, natural, SFT-mixture marked; table beside it with Clopper–Pearson intervals | `confirm_detector_*.csv` + saved exploratory CSVs | separation, dose-response, overlap at the low end |
| F7 | quantification | w_pos MAE with and without a position intervention, per model | `confirm_quant_*.csv` | quantification needs an intervention (table family) |
| F8 (app.) | design competitors | MAE/L1 vs cost for all methods | `e1_*.csv` | static c-optimal ties |
| F9 (app.) | scale/spurious-reward | ΔIID vs Δ mechanism weight by model | `e6_scale_spurious.csv` | descriptive |

## 5. Tables
| ID | Content | Source |
|---|---|---|
| T1 | pre-registered verdicts with annotations (fail, vacuous, not evaluable) | `prereg_v3_confirmatory_verdict.csv` |
| T2 | model zoo, hardware, calibration gate numbers | `confirm_calibration_gate.csv` |
| T3 | detector summary: agent- and condition-level rates with Clopper–Pearson intervals; confirmed after P1 | `confirm_detector_*.csv` |
| T4 | deviations log | `docs/PREREG_v3_DEVIATIONS.md` |
| T5 | theory verification (noncentral deviance, adaptive Le Cam) | `theory_*.csv` |
| T6 (app.) | design competitors | `e1_*.csv` |
| T7 (app.) | estimand comparison vs counterfactual credit / active intervention design | hand written |

**Exploratory outputs that exist only in your session and must be saved before use** (write each to `results/tables/explore_*.csv` from a notebook cell): the profile-draw sweep; the clone-cluster tolerance sweep; the pooled fixed-direction AUCs; the leave-condition-out conformal tables; the two-stage confirmation; the arithmetic SFT-mixture table (drops, statistics, flags); the arithmetic all-natural calibration and LOCO result; the guess-column check.

## 6. Section-level content specs (what to establish, in order; you write the prose)
**Introduction.** (1) Why a score is not a capability claim: two agents, equal score, different mechanism. (2) Why existing tools fall short (OOD tests have no estimand; counterfactual credit assigns credit to actions; active design targets environment structure). (3) The estimand and the output types. (4) The three results, ending with the C3 number. (5) A one-line statement of scope and honesty (planted shortcut; behavioural claims only).
**Formulation.** Define: latent state and rule θ; nuisance ψ; valid intervention (θ preserved and oracle solvable, with the two invalid decoys as examples); reference mechanisms *by construction of the training distribution*; the response matrix and the calibration device; the mixture model and the logit-link variant; the hypothesis family and its role; certificate outputs (certified mechanism-dominant, certified not, abstain). State assumptions A1–A4 once and refer to them.
**Identifiability.** T1 with the corollary; T2 with the corrected scope of (c); the audit definition (relative residual, noncentrality, power) and the simplex-versus-span caveat; Lemma 0.
**Certification.** T4 stated for exact mixtures with the three exclusions; the robust region; T5a–b; the nested statistic and why the absolute test is uninformative; T7 with its failure mode; the two-stage protocol and its circularity caveat.
**Protocol.** Tiers (controlled; RL gridworld; LLM table family; LLM arithmetic family); model list and hardware; references and the calibration gate; shift families (spanned, exotic/format, omitted-intervention); frozen analysis; deviations; evaluation-prompt coupling.
**Results.** Order for impact: (a) absorption and the audit; (b) detector (ranking, mixed agents, natural false positives, why a score threshold fails); (c) quantification and its non-replication; (d) prediction and its boundary, plus the ridge catch-up; (e) arithmetic family and what did not replicate; (f) the verdict table.

## 7. Abstract slots and introduction paragraph roles (fill each with one sentence you write)
Abstract: problem → why scores/OOD fail → output → identifiability result → absorption result with the number → detector and its requirement → boundary in one clause.
Intro paragraphs: context; gap; idea; contributions; roadmap-free closing sentence.

## 8. Related-work audit (verify every reference yourself; keep a dated search log)
Topics: shortcut learning and goal misgeneralisation; spurious/random rewards in RLVR (the 2026 paper in your proposal; read in full); reward-hacking benchmarks; counterfactual credit assignment (Meng 2026; read in full); partial identification (Manski); latent-class/mixture identifiability; optimal experimental design (Chernoff 1959; Kiefer–Wolfowitz); linear-bandit best-arm identification and transductive design (Soare–Lazaric–Munos 2014; Fiez et al. 2019); anytime-valid inference (Ville; Howard–Ramdas–McAuliffe–Sekhon 2021); conformal prediction (Vovk et al.; split-conformal); misspecified-MLE theory (White 1982); boundary likelihood-ratio theory (Chernoff 1954; Self–Liang 1987); behavioural testing (CheckList-style) and causal-abstraction/interchange interventions (to separate behavioural identifiability from mechanistic claims). A "nobody has done X" claim needs the search log (queries, dates, venues).

## 9. Limitations (all must appear)
1. The shortcut is planted; natural agents never learned position (drop 0.0). 2. One latent structure rendered twice (table, arithmetic). 3. Natural class: 1–2 behaviours (table family), bimodal (arithmetic); false-positive evidence is about converged lookup agents. 4. Evaluation prompts share the training generator: agents with equal training length and seed are scored on identical prompts, including across models; cross-model independence overstated; Qwen-3B ≈ 7B. 5. Condition-level intervals are wide (e.g. 1/17, 3/3). 6. The detector needs a calibration set from the tested population; exchangeability fails otherwise (arithmetic). 7. The detector is validated only for shortcuts with a reference column; unknown shortcuts remain invisible. 8. T4 holds for exact mixtures and a correct reference matrix; learned agents are not exact mixtures; certificates for them are conditional on the model. 9. Quantification contrast not replicated in arithmetic. 10. A fitted regression catches CAPID with 8–32 labelled agents. 11. Exotic/format shifts do not separate mechanisms; no advantage there. 12. Several analysis choices were made after seeing exploratory data (deviations log). 13. Small models and sample sizes; costs and hardware constrain scale. 14. Behavioural claims only; no claim about internal computation.

## 10. Reviewer FAQ → pointer
"Just regression on OOD scores?" C7/C8 and label-budget table (state the catch-up). "Just c-optimal design?" Appendix C9 (say so; the paper does not claim it). "Toy tasks?" two renderings, 3 models each, RL gridworld; limitations 2–3. "Planted shortcut?" limitation 1; the paper's claims are about detection and absorption of a *known* shortcut. "Detector is the score in disguise?" pooled fixed-direction AUCs (0.53/0.48 vs 1.0), SFT-mixture agents inside the natural score band. "No calibrated null?" T7, its scope and the arithmetic failure. "Anytime validity with estimated A?" T4 (union region) and its exclusions. "Circular references?" references by training distribution, held-out reference seeds, an omitted nuisance never seen by the references. "Mechanism claims?" behavioural only.

## 11. Terminology (keep consistent)
*Mechanism* (reference behaviour by construction), *mixture/profile* (w), *battery* (set of valid interventions), *certificate* (certified / abstain), *detector statistic* (D_K − D_{K+1}), *screen* (conformal flag), *confirmation* (behavioural P1 drop), *planted* vs *natural* agents, *spanned* vs *exotic* shifts.

## 12. Submission checklist (IJCAI-style; confirm every item with the call for papers)
Double-blind: anonymise paper, supplement, code and config hashes. Page limits and reference pages. Reciprocal-review obligation. Generative-AI policy: confirm what is allowed and how to disclose (log in `PREREG_v3_DEVIATIONS.md` §G). Reproducibility checklist: one notebook, frozen configs, caches, seeds, hardware and hours. Compute disclosure (GPU types and approximate cost). Ethics/broader impact: no human data; evaluation methodology only. Every number traceable to a CSV; all failed or vacuous criteria reported. Code/data release plan (anonymous during review).

## 13. Writing workflow and schedule (verify the deadlines yourself: abstract Jan 4, full paper Jan 11)
Order: (1) one-sentence claims C1–C10 with their numbers; (2) captions F3–F7 and T1–T3; (3) theory statements, then proofs; (4) protocol and limitations; (5) related work from the audit; (6) introduction and abstract last. Suggested blocks: through Dec 14 claims, captions, theory statements; Dec 15–21 proofs and protocol; Dec 22–28 results and limitations; Dec 29–Jan 3 related work, introduction, abstract; Jan 4 abstract submission; Jan 5–10 internal review, appendix, anonymisation, checklist; Jan 11 submit.
**Cut order if over length:** C10 → design competitors → overlap ablation → T8 detail → second-family detail (keep its headline). **If an element fails late:** drop C6 (quantification) before dropping C3/C4.

## 14. Fallback framing and venues
If the detector's arithmetic validation remains unavailable, state C4 for the table family only. A workshop or a journal that values correctness and honest limitations suits the current evidence; a top-ML main track would additionally need a natural shortcut, a third structure, and independent replication.