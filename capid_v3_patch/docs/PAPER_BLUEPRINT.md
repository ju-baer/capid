# Paper blueprint (structure, evidence map, work items). NOT manuscript text.
IJCAI's generative-AI policy restricts AI-generated ideas/arguments/analyses/initial text. This file is a planning and evidence checklist;
write the claims, proofs and prose yourself and confirm disclosure rules with the organisers. I can critique drafts you write.

## 0. Decide the paper from the results (this is the main strategic step)
| Outcome of v3 | Paper you can write |
|---|---|
| Q4 passes in most models | "Identifiability + certification + zero-fit prediction of structural shifts" (strongest) |
| Q4 fails, Q2/Q3/Q5 hold | "Behavioural identifiability of capability mixtures: exact criterion, anytime-valid certificates, and silent misattribution to unmodelled shortcuts" (still a real paper) |
| Q1 fails | Do NOT sell the design rule; say classical c-optimal design suffices and that the *validity constraint* is what matters |
| Q5 fails | Soften the 'misattribution' claim; keep the criterion + certificates |
Recommended headline (if Q5 holds): *a fixed behavioural test battery can certify a capability claim only relative to a hypothesis family; omitted shortcuts masquerade as capability and a goodness-of-fit test alone does not catch them; adding the right intervention restores identification.*

## 1. Claim -> evidence -> kill switch
| ID | Claim | Evidence | Kill switch |
|---|---|---|---|
| C1 | IID evaluation cannot identify the mixture (exact criterion) | Thm 1 + identified-set figure (v2 notebook §2) | none (math) |
| C2 | >= K-1 informative valid interventions are necessary; error governed by sigma_min; stable to noise in A | Thm 2 + perturbation check + overlap ablation | overlap trend not monotone -> use Fisher-based conditioning |
| C3 | Certificates are anytime-valid and robust to estimated A | Ville argument + optional-stopping + E3 | E3 coverage < .93 -> robust region default |
| C4 | Risk-coverage is favourable on hard (boundary) cases | E2 | risk > .05 -> report as limitation |
| C5 | Unmodelled shortcuts cause false capability certificates; family expansion with the right intervention fixes it | E5 across >= 2 model sizes | Q5 fails |
| C6 | Mixture profile predicts exotic shifts without labels, and beats fitted models at low label budgets | E4 | Q4 fails -> drop C6 |
| C7 | RL improves score without improving capability under spurious-reward controls; effect vs scale | E6 | descriptive |
| C8 | Design: targeted vs classical c-optimal / EIG | E1 | Q1 fails -> drop |

## 2. Theory work items (what a reviewer will check)
1. **T1** rank/affine-independence criterion: elementary, state it cleanly, show the linear AND logit-link versions (logit: columns of logit(A) affinely independent).
2. **T2** minimum design size K-1; perturbation bound ||w_hat-w|| <= (||dp||+||dA|| ||w||)/sigma_min: prove (LS on affine hull); relate to Fisher conditioning for the binomial likelihood.
3. **T3** adaptive Le Cam / Fano with *expected* intervention counts (chain rule of KL under adaptive sampling) + cost weighting. Fixed-design version is not enough for the paper.
4. **T4** anytime validity: Ville inequality for the flat-prior mixture likelihood ratio; extend to estimated A via union over an A-confidence set (coverage >= 1 - delta - eta).
5. **T5** misspecification: estimator converges to the KL projection; deviance test power as a function of the residual of the omitted column's projection off span(A); this explains *why* a position-reliant agent can be undetected (residual in span) -> formal statement of E5.
6. **T6 (only if E1 supports it)** relation between greedy targeted variance reduction and c-optimal design (Kiefer-Wolfowitz-type equivalence for the linear case); otherwise delete.

## 3. Related-work audit (verify each reference yourself; do not cite from this list blindly)
* Shortcut learning, spurious correlations, goal misgeneralisation (Geirhos et al.; Langosco et al.; Shah et al.), IRM (Arjovsky et al.).
* Spurious / random rewards in RLVR (the 2026 Shao et al. paper in your proposal), reward hacking benchmarks, counterfactual credit (Meng 2026) - read fully, write the estimand difference in one table.
* Partial identification (Manski); mixture identifiability; latent-class models.
* Optimal experimental design (Chernoff 1959; Kiefer-Wolfowitz), linear-bandit best-arm identification and transductive design (Soare-Lazaric-Munos 2014; Fiez-Jain-Jamieson-Ratliff 2019) - your design baselines must be argued against these.
* Anytime-valid inference (Ville; Howard-Ramdas-McAuliffe-Sekhon 2021; Ramdas et al.).
* Behavioural testing / CheckList-style evaluation, causal abstraction and interchange-intervention work in interpretability (to separate behavioural identifiability from mechanistic claims).
* Dated claim "no one has done X" requires a documented search log (queries, dates, venues).

## 4. Section / page plan (IJCAI: 7 + 2 refs; NeurIPS/ICLR: 9 + appendix)
1 Intro (0.8) - problem, the gap, 3 contributions, one-sentence results. 2 Related work (0.6). 3 Formulation: latent task, valid interventions, mixture estimand, hypothesis family (1.0).
4 Identifiability theory T1-T3 (1.4). 5 Certificates: anytime region, robustness to A, misspecification detection (0.9). 6 Experimental protocol, tiers, baselines, pre-registration (0.8).
7 Results: E5 misattribution (lead result if it holds), E2/E3 certificates, E4 prediction, E6 scale (1.3). 8 Limitations (0.4). Appendix: proofs, E1 design study, ablations (validity, link, overlap), prompts, hyper-parameters, compute, seeds, full verdict tables.

## 5. Main-text figures/tables
F1 schematic + identified-set shrinkage. F2 misattribution (E5: sigma_min bars, false mech-dominance K=3 vs K=4, per model). F3 risk-coverage + anytime coverage. F4 held-out prediction: ridge vs CAPID by family + label-budget curve (or drop). F5 scale + spurious-reward panel.
T1 pre-registered verdict table (all rows). T2 design competitors (appendix if Q1 fails). T3 model zoo + calibration.

## 6. Reviewer FAQ -> pointer
"Just regression on OOD scores?" E4 (leave-family-out, label budget). "Just c-optimal design?" E1 (state it). "Toy tasks?" tiers 0-3, 1.5B-8B, two nuisance channels, format shifts, one external-validity limitation stated.
"Mechanism claims?" behavioural only; no internal claims; causal-abstraction work is complementary. "Circular references?" refs built by training-distribution design; held-out seeds; E5 uses a nuisance the references never saw.
"Anytime validity with estimated A?" T4 + E3. "Reproducibility?" frozen configs, seeds, caches, one-command notebook, compute disclosed.

## 7. Schedule (today = Dec 6; verify IJCAI-27 dates yourself)
Dec 6-8 calibrations (1 small + 1 large model), freeze PREREG_v3 + config hash. Dec 9-14 E1-E3 full local; E4 RL; E4/E5 on 3B + 8B. Dec 15-20 theory T3-T5 proofs (parallel). Dec 21-27 remaining models, seeds, E6.
Dec 28-Jan 3 writing + figures from CSVs. Jan 4 abstract. Jan 5-10 internal review, appendix, anonymisation, checklist. Jan 11 submit. Cut line: if E5 or E4 are not done by Dec 27, submit the identifiability/certificate paper (C1-C4) and hold E4-E7 for the extended version.
