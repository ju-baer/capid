# Theory notes (final): statements, assumptions, proof blueprints, evidence, and corrections
These are *blueprints*: each result has exact assumptions, a numbered chain of steps naming the tool used at each step, the quantity to verify, and what we checked numerically. Writing the formal proofs out (and checking every constant) is yours. I will check your written proofs line by line when you have them. Several statements below are **narrower than I first stated them**; the corrections are marked ⚠.

## 0. Setting and notation
* K mechanisms with response columns a_1..a_K ∈ [0,1]^I; rows are interventions. An *agent* with mixture w ∈ Δ^{K−1} succeeds on intervention i with probability p_i(w) = (Aw)_i (linear link). A *battery* S is a set of rows; at row i the evaluator observes counts y_i ~ Bin(n_i, p_i).
* Q ∈ R^{K×(K−1)}: orthonormal basis of 1^⊥ = {v : 1'v = 0}. σ_min(A_S Q) is the smallest singular value (0 if |S| < K−1).
* kl(p‖q) = KL(Bern(p)‖Bern(q)).
* *Calibration* with factor q ∈ (0,1]: p ↦ q p + (1−q)/4 (mixing with uniform guessing over four letters).

## Lemma 0 (calibration is an affine reparameterisation)
**Statement.** If A' = qA + ((1−q)/4) 1 1' with q > 0, then A'Q = qAQ; hence identifiability (T1) is unchanged, σ_min scales by q, and ranking of designs by conditioning is unchanged.
**Blueprint.** (1) 1'Q = 0 so the rank-one term vanishes on 1^⊥. (2) A'Q = qAQ. (3) singular values scale by q. **Status:** exact. **Use:** justifies reporting the equal-IID calibration only as a device for the T1 demonstration, and the raw (target 1.0) matrix for prediction.

## T1 (exact identifiability criterion)
**Statement.** For a battery S, the map w ↦ A_S w is injective on Δ iff the columns of A_S are affinely independent iff σ_min(A_S Q) > 0. *Corollary:* if every column takes the same value on every row of S (equal-IID calibration with S = {IID}), A_S w is constant and the identified set of any agent is all of Δ.
**Assumptions.** None beyond the model p = A_S w.
**Blueprint.** (1) Two simplex points differ by v ∈ 1^⊥, v = Qz. (2) A_S w = A_S w' ⇔ A_S Q z = 0. (3) Injective on Δ ⇔ ker(A_S Q) = {0} ⇔ rank(A_S Q) = K−1 ⇔ σ_min > 0. (4) Affine independence: Σ c_k a_k = 0 with Σ c_k = 0 means c ∈ ker(A_S) ∩ 1^⊥, which is the same condition. (5) Injectivity on Δ vs on its affine hull: if a nonzero v ∈ ker(A_S) ∩ 1^⊥ exists, pick an interior w and ε small, then w ± εv ∈ Δ are distinct with equal image. (6) Corollary: constant rows give A_S Q = 0.
**Evidence.** Identified-set figure; tests `test_iid_row_rank_one_and_two_interventions_identify`. Two informative valid interventions identify the 3-mechanism mixture (K−1 = 2).

## T2 (minimum size, conditioning, estimated-reference robustness)
**Statement.** (a) |S| ≥ K−1 informative rows are necessary. (b) ‖w − w'‖₂ ≤ ‖A_S(w − w')‖₂ / σ_min(A_S Q) for w, w' ∈ Δ. (c) ⚠ For least squares on the affine hull with perturbed data (A+E, p+δ): to first order ‖ŵ − w‖ ≲ (‖δ‖ + ‖E‖‖w‖)/σ_min **when the unperturbed system is consistent (zero residual)**. With a nonzero residual r (misspecified model) the standard least-squares perturbation bound has an additional term of order κ²‖r‖ (κ = condition number of A_S Q), so (c) must not be quoted for misspecified agents.
**Blueprint.** (a) rank(A_S Q) ≤ |S|. (b) ‖A_S Q z‖ ≥ σ_min‖z‖ and ‖Qz‖ = ‖z‖. (c) write w = w0 + Qz, apply the Björck/Wedin least-squares perturbation theorem to A_S Q, specialise to zero residual, drop second-order terms; state the smallness condition ‖E Q‖ < σ_min.
**Evidence.** 500 random perturbations; actual/bound ratio computed (`perturbation_bound`, unit test with factor 1.5 slack). **Open:** a nonasymptotic bound for the estimator actually used (grid posterior mean).

## T3 (adaptive Le Cam / Bretagnolle–Huber lower bound)
**Statement.** Let π be any adaptive, possibly randomised, data-dependent policy choosing interventions I_1, I_2, … with batches of M episodes, run for a stopping time τ with E[τ] < ∞ (or bounded). Then
KL(P_w^π ‖ P_{w'}^π) = M Σ_i E_w[N_i] kl(p_i ‖ p'_i), N_i = number of rounds spent on i.
Consequently any test ψ of w vs w' has average error ≥ ½(1 − sqrt(KL/2)) (Pinsker) and ≥ ¼ exp(−KL) (Bretagnolle–Huber). Under a cost constraint Σ c_i M E_w[N_i] ≤ C: KL ≤ C · max_i kl_i/c_i, so certifying at error δ requires C ≥ log(1/(4δ)) / max_i(kl_i/c_i) (BH form) or C ≥ 2(1−2δ)²/max_i(kl_i/c_i) (Pinsker form).
**Blueprint.** (1) History H_T = (I_1,Y_1,…). P_w(H_T) = Π_t π_t(I_t|H_{t−1}) f_{w,I_t}(Y_t). (2) The policy factors cancel in dP_w/dP_{w'}. (3) The log-likelihood ratio is Σ_t log f_{w,I_t}(Y_t)/f_{w',I_t}(Y_t). (4) Condition on (H_{t−1}, I_t): the conditional expectation under w is M·kl(p_{I_t}‖p'_{I_t}) (batch of M iid Bernoulli). (5) Sum over t; Wald's identity for the stopping time gives the formula with E_w[N_i]. (6) TV ≤ sqrt(KL/2) (Pinsker) or the BH inequality P_w(A) + P_{w'}(A^c) ≥ ½ exp(−KL). (7) Equal-prior error is ½ of the sum of the two errors. (8) Cost: KL = Σ_i (c_i M E N_i)(kl_i/c_i) ≤ C max_i kl_i/c_i.
⚠ The Pinsker form has the wrong scaling in δ for small δ; use BH for the log(1/δ) rate and state Pinsker only as a clean finite-sample bound.
**Evidence.** Data-dependent policy simulated for budgets 1, 2, 3 calls (bound > 0.2 in all, empirical error ≥ bound − 0.01 in all). **Open:** a matching upper bound (a sequential probability-ratio test on the best intervention attains E[τ] ≈ log(1/δ)/KL, Chernoff 1959) to state order-optimality; extension from two points to the K-vertex problem (Fano).

## T4 (anytime-valid region) and what it does NOT say
**Statement.** Let W be a finite grid containing the true w*, π a strictly positive prior on W, L_t(w) = Π_{s≤t} f_{w,I_s}(Y_s). Define M_t(w) = Σ_{w'} π(w') L_t(w') / L_t(w) and R_t = {w : M_t(w) < 1/δ} (equivalently L_t(w) > δ Σ π L_t; flat π: δ · mean L_t). If the model is correct and A is known, P_{w*}(∃t : w* ∉ R_t) ≤ δ, for any predictable design, hence at any stopping time.
**Blueprint.** (1) Policy factors cancel in L_t(w')/L_t(w*). (2) Under P_{w*}, E[f_{w',I_t}(Y_t)/f_{w*,I_t}(Y_t) | H_{t−1}, I_t] = 1 provided the support of w' is within that of w* (true with probabilities clipped to (0,1)). (3) So each ratio is a nonnegative martingale and so is the mixture M_t(w*), with M_0 = 1. (4) Ville's maximal inequality: P(sup_t M_t ≥ 1/δ) ≤ δ. (5) Coverage statement is the complement.
**Estimated reference matrix.** If 𝒜 is a (random) set with P(A ∈ 𝒜) ≥ 1−η built from reference data independent of the agent data, the union region ∪_{A'∈𝒜} R_t(A') has miscoverage ≤ δ + η. Blueprint: on {A ∈ 𝒜}, R_t(A) ⊂ union; union bound.
⚠ **Not covered:** (i) *misspecification* — if the agent's true success vector is not of the form A w, M_t(·) is not a martingale for any w and the region carries no coverage guarantee (it need not contain the KL projection w̃). Certificates for learned agents are therefore conditional on the mixture model; the controlled tier (exact mixtures) tests T4, and learned agents are used only for ranking/detection. (ii) the bootstrap-union in `robust.py` approximates 𝒜 heuristically; a rigorous 𝒜 needs, e.g., Clopper–Pearson boxes with a Bonferroni correction and corner enumeration. (iii) truth off the grid needs a prior with a density; the implementation approximates it with the grid.
**Evidence.** Optional-stopping miscoverage 0 / 300 at δ = 0.05 (the region is conservative; in the unit test the fixed-n LR region had miscoverage 0.04 under the same optional stopping, so the contrast between the two is small at these budgets and should not be sold as a demonstration that fixed-n regions fail); fixed-n LR coverage 0.933 at cost 480.

## T5 (omitted mechanism: absorption, detectability, invisibility)
**T5a Absorption.** Statement: the maximum-likelihood estimate of a K-mechanism model fitted to an agent with true success vector p* converges to the KL projection w̃ = argmin_{w∈Δ} Σ_i ρ_i KL(Bern(p*_i)‖Bern((Aw)_i)), ρ_i = lim n_i/n. For an agent that is a pure omitted mechanism a, a certificate "mechanism-dominant" is issued iff w̃_mech ≥ ½. Blueprint: (1) average log-likelihood converges uniformly on compact Δ to −Σρ_i[H(p*_i)+KL_i]. (2) argmax consistency (White 1982) when the minimiser is unique; set-valued otherwise. (3) read off w̃. Evidence: K=3 fit certified every position-reliant agent mechanism-dominant (1.0), and also every non-reliant one (1.0): the 3-mechanism model had no discriminating power here.
**T5b Detectability.** Statement: for fixed S, the deviance of the K-model, D = 2[ℓ_sat − ℓ(ŵ)], satisfies D ≈ χ²_{|S|−(K−1)}(λ) with λ = 2n · min_w Σ_i KL(p*_i‖(Aw)_i), power 1 − F_{ncχ²}(χ²_{1−α,df}; λ). ⚠ Assumptions: (i) the misspecification is *local* (p* within O(n^{−1/2}) of the model manifold); for fixed misspecification D grows linearly in n and the noncentral χ² is only an approximation for moderate λ; (ii) the projection w̃ is interior to the simplex; on the boundary the limit is a mixture and df is not |S|−(K−1).
Blueprint: (1) D = 2n Σ ρ_i KL(p̂_i‖p_i(ŵ)). (2) Quadratic expansion of KL: 2KL ≈ Σ (Δp)²/(p(1−p)). (3) ŵ is the weighted projection onto the model tangent space (dim K−1). (4) Under local alternatives p̂ = p̃ + n^{−1/2}(Z + h), Z standard normal in the weighted metric, D → ‖Π^⊥(Z + h)‖², noncentral χ² with noncentrality ‖Π^⊥ h‖² = λ.
⚠ **Correction:** the Pearson-weighted noncentrality I first used differs from 2n·KL at third order and was 9–10% too large for strongly misspecified agents (λ in the hundreds). The KL form fixes it.
Evidence: mean deviance within ≈1% of df+λ at n ≥ 500 for three omitted-mechanism mixtures; KS ≈ 0.03; the two projections tested include interior and near-boundary cases.
**T5c Invisibility.** Statement: if the omitted column a lies in {A_S w : w ∈ Δ} (a *simplex* point, not just the linear span), then on S the agent's behaviour law equals that of the K-mechanism agent with weight w_a, no test or estimator based on S can tell them apart, and λ = 0. The unconstrained relative residual ‖a − A_S c‖/‖a‖ is a *necessary-condition diagnostic*: a small residual with Σc ≠ 1 or c ∉ Δ does not imply mimicry. Blueprint: same law ⇒ same data distribution ⇒ T1 applied to [A a] (affine dependence of the augmented columns is the exact condition for non-identifiability).
Evidence (real references, equal-IID calibrated): relative residual of the position column against the three modelled columns 0.002 (I0–I5), 0.151–0.155 (I0–I7), 0.366–0.462 (+P1, +P1,P2); audit λ = 122.8 (I0–I7) and 1094.7 (+P1,P2), σ_min 0.26 → 0.525. Interpretation: hint reversals and base-rate flips cannot separate position from lookup; perceptual-noise interventions (I6, I7: position unaffected 0.79, lookup 0.53) are what make it detectable. Note: the coefficient vector (0.95, 0.08, 0.08) sums to 1.11, outside the simplex, so the I0–I5 battery is *nearly* but not exactly mimicked.
**T5d Absolute vs relative testing.** The absolute deviance test is uninformative for learned agents that are not exact mixtures (flags 100%; AUC for the omitted-shortcut label 0.04). The nested statistic D_K − D_{K+1} ranks the omitted mechanism (AUC 1.0 vs matched and natural negatives; fixed-direction pooled AUC 1.0 vs I0-score 0.53/0.48). Its textbook null is not valid for learned agents (see T8).

## T6 (quantification needs conditioning)
**Statement.** The error of an estimate of the omitted weight is bounded by (noise)/σ_min of the battery restricted to the K+1 columns (T2b). Evidence: σ_min 0.266 (I0–I7) vs 0.525 (with P1,P2); w_pos MAE vs the behavioural proxy 0.268–0.273 vs 0.009–0.012 (table family, two models).
⚠ The improvement in MAE (≈25×) is much larger than the σ_min ratio (≈2×), so σ_min alone does **not** explain the magnitude; the weighted (Fisher) conditioning of the position direction does. Report this as an empirical contrast supported qualitatively by T2, and derive the Fisher-based prediction as future work. The contrast did not replicate in arithmetic (no agent used the shortcut; proxy ≈ 0, result vacuous).

## T7 (split-conformal screening validity)
**Statement.** Let s_1..s_n be calibration statistics and s the test statistic. If (s_1..s_n, s) are exchangeable under the "null" population, p = (1 + #{j : s_j ≥ s})/(n+1) satisfies P(p ≤ α) ≤ α, and the smallest attainable p-value is 1/(n+1). Blueprint: (1) by exchangeability the rank of s among n+1 values is uniform on {1..n+1} (ties make it conservative). (2) P(p ≤ α) = P(rank among the top ⌊α(n+1)⌋) ≤ α.
Scope: marginal over the draw of the calibration set; no guarantee conditional on a condition or seed. ⚠ **Fails when exchangeability fails.** Arithmetic family: the calibration pool (24 agents, max 0.89, mostly 0) vs a natural test population with maximum 26.1 — the nominal 5% guarantee does not apply and the observed false-positive count (10% of natural test agents) is expected. Enlarging the pool to all 48 natural agents gave LOCO false positives 2/48 (4.2%) and 8/9 detections of the SFT-mixture agents (exploratory).

## T8 (nested-model statistic: asymptotics and dose-response)
**Statement.** If the K-mechanism model is exactly correct, D_K − D_{K+1} → ½χ²_0 + ½χ²_1 (true parameter on the boundary w_pos = 0 of the simplex; Chernoff 1954, Self–Liang 1987). Under local alternatives with omitted weight g, the statistic is approximately noncentral with λ(g) increasing in g; for a mixture agent p = (1−g)A w_0 + g a, the leading term is λ ≈ n g² ‖r‖²_W where r is the residual of a off the span in the Fisher metric W (to be verified).
⚠ Not claimed: the null for learned agents (natural statistics range 0–26, far above the χ² null); the quadratic form (observed statistic vs behavioural drop is roughly linear over the tested range: 30.9, 81.2, 159.7 at drops 0.167, 0.455, 0.693; the quadratic regime saturates because agents are not exact mixtures). Dose-response is empirical (Spearman 0.917, n = 9, exploratory).

## Checks already implemented (`capid.theory_checks`, tests)
* T1/T2: rank, σ_min, perturbation bound ratio.
* T3: adaptive Le Cam with a data-dependent policy.
* T4: optional-stopping coverage.
* T5b: simulated deviance vs ncχ²(df, λ_KL).
* T5c: `audit.audit_table` (relative residual, λ, power).

## What to write formally (checklist for you)
1. T1, T2(a,b), Lemma 0: short exact proofs.
2. T3: full chain-rule proof with the stopping-time conditions; add the BH version; state tightness as open or prove the SPRT upper bound.
3. T4: martingale proof; separate "known A", "estimated A with a valid 𝒜", and "misspecified"; make the grid-vs-density remark.
4. T5: state a→w̃ (absorption) as a proposition, prove T5b under the local/interior assumptions, T5c as a corollary of T1 on the augmented matrix.
5. T7: three-line exchangeability proof and the explicit failure mode.
6. T8: cite the boundary-LR theory for the null; label the dose-response as empirical.
7. Decide whether T6 stays a remark or gets the Fisher-conditioning derivation.