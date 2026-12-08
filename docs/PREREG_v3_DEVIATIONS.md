# Deviations from PREREG_v3 — log (document date 2026-12-07)
Everything below was decided **after** looking at data unless marked otherwise. Every item is **exploratory** in the paper and stays out of the abstract. Fill the per-row dates/commits with
`git log --date=short --format="%ad %h %s" -- docs configs src notebooks` (I cannot see your repository history, so I have not invented dates or hashes).

| # | Change | What was seen | Why | Date | Commit | Status |
|---|---|---|---|---|---|---|
| 1 | Prediction calibration target 0.8 → 1.0 | LLM CAPID predictions flat at ≈0.80 for agents scoring 0.84–0.95 | the equal-IID calibration caps predictions; it is kept for the Theorem-1 demonstration only | | | exploratory |
| 2 | Constant 0.25 "guess" column | format shifts overpredicted by +0.03…+0.08 | non-discriminating shifts: every mechanism ≈1.0, agents <1 | | | exploratory |
| 3 | Continuous reliance + thresholds 0.1 / 0.2 / 0.3; Spearman(drop, w_mech) | binary label (drop>0.2) split the weakest planted condition (drop 0.165–0.20) | sensitivity | | | exploratory |
| 4 | Planted shortcuts `posnoisy*`; matched controls `noisyctl*`, `hintearly*`; natural `nat*` | natural agents never learned position (drop 0.0) | need positives and matched negatives | | | exploratory |
| 5 | Relative deviance detector (dev K=3 − dev K=4) | absolute goodness-of-fit flagged 100% of agents (AUC 0.04) | absolute test uninformative for non-mixture learned agents | | | exploratory |
| 6 | Threshold rule: 95%-recall → max over calibration negatives → split-conformal | each rule superseded by the next; leave-family-out showed controls' scale ≠ natural agents' scale | selection on data; conformal needs a calibration set from the tested population | | | exploratory (superseded rules reported) |
| 7 | Condition expansion (12 `nat*`, 3 `posnoisy*`) | condition-level intervals too wide | tighten | | | confirmatory test of #5–#6 (3/36 agents, 1/12 conditions flagged) |
| 8 | Two-stage protocol (screen on I0–I7, then measure P1) | 3 false positives, all half-length-trained natural agents (I0−P1 = 0) | operational | | | exploratory; the confirmation quantity (I0−P1) is also the behavioural label, so it cannot validate the screen |
| 9 | Direction-free AUC dropped; fixed-direction AUC + pooled negatives | direction-free AUC hid a sign flip of the score across control families | integrity | | | correction |
| 10 | Noncentrality functional: Pearson-weighted LS → 2n·min KL | simulated deviances ~9–10% below df+λ, not shrinking with n | the deviance is a likelihood-ratio statistic | | | correction (verified: mean within ≈1% at n≥500, KS≈0.03) |
| 11 | Claim withdrawn: "position interventions P1/P2 restore identification" | K=4 *without* P had lower false mech-dominance than with P; predicting P1,P2 from I0–I7 was no better with the position column | what helps ranking is the omitted *mechanism column*; what helps *quantification* is a position intervention (w_pos MAE 0.30 → 0.01) | | | correction |
| 12 | Binary "false mech-dominance" replaced by continuous recovery | a 70/30 lookup/position agent is legitimately mechanism-dominant | metric flaw | | | correction |
| 13 | Format shifts X1–X5 / G1–G5 reported as a boundary, not as tests; minimum reference spread rule (≥0.30) | spreads 0.09–0.23 (G), ≈0 (X) | shifts that do not separate mechanisms cannot test a mechanism model | | | exploratory |
| 14 | Second task family (modular arithmetic, answer-key, copy-first-operand) | reviewer-generality gap | replication | | | confirmatory (frozen) |
| 15 | Guard: conformal test refuses calibration sets with fewer than 1/α agents | synthetic test: min attainable p = 0.10 > α | statistical feasibility | | | design |
| 16 | Model-count threshold in the frozen criterion: "4 of 5" → "2 of 3" | confirmatory design uses 3 models | consistency with the config | | | pre-launch |

Findings that are *not* deviations but must appear as limitations: planted (not natural) shortcut; one latent structure rendered twice; Qwen-3B and Qwen-7B behave near-identically (treated as one setting); fitted ridge catches CAPID with 8–32 labelled agents on pooled shifts; detector needs a calibration set from the tested population.
