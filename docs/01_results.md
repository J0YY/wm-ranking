# Results so far

Status as of 30 November 2026. Every result below is either proved, checked exactly in a toy, or both. The estimators are validated (X0), and a 16-model pilot on HalfCheetah has run (X1 pilot section, rerun on 30 November with corrected true scores and the finite-ε predictor). The evidence ledger at the end maps each claim to its script and log.

## The claim the paper rests on

A world model ranks nearby policies correctly to the extent that its policy gradient points the same way as the true policy gradient. Result 1 makes this exact. Results 2 to 5 follow from it: what perfect ranking requires, how rankings change while the model trains, and how to collect training data so that rankings improve. Result 3, the earlier contrast identity, is the finite-gap version of the same statement. Result 7 describes one mechanism that pushes the alignment toward zero.

## Setting and notation

We compare policies in a discounted Markov decision process with discount γ. The world model is a second process on the same states and actions, with its own transitions and rewards, and every simulated rollout starts from the real initial-state distribution. A judge that scores success counts as part of the model's reward.

| Quantity | Real world | World model |
|---|---|---|
| Expected discounted score of π | J(π) | Ĵ(π) |
| Normalized discounted share of time π spends in s | d^π(s) | d̂^π(s) |
| Value of action a in s, then following μ | Q^μ(s,a) | Q̂^μ(s,a) |
| Advantage of a over μ at s | A^μ(s,a) = Q^μ(s,a) − V^μ(s) | Â^μ(s,a) |
| Score gap between π and μ | Δ = J(π) − J(μ) | Δ̂ = Ĵ(π) − Ĵ(μ) |

Ranking quality is Kendall's τ between true and model scores over a set of policies.

---

## Result 1. The arcsin law

**Statement.** Let checkpoints be perturbations of a base policy, φ = φ₀ + εu with u ~ N(0, Σ), for any smooth parameterization π_φ. Let g = ∇J(φ₀) be the true policy gradient and ĝ = ∇Ĵ(φ₀) the policy gradient computed inside the world model, with the model's own occupancy and advantages. Define the alignment

$$\rho = \frac{g^\top \Sigma\, \hat g}{\sqrt{g^\top \Sigma g}\,\sqrt{\hat g^\top \Sigma \hat g}}.$$

As ε → 0, for any number K ≥ 2 of checkpoints,

$$\mathbb{E}[\tau] = \tfrac{2}{\pi}\arcsin \rho .$$

If each model score carries independent rollout noise of variance σ², ρ is replaced by ρ·√(S/(S+σ²)), where S = ε² ĝᵀΣĝ is the variance of model scores across checkpoints.

**Meaning.** Ranking quality depends only on the direction of the model's gradient. A model whose scale is far off still ranks nearby checkpoints perfectly, and a model with small errors in the wrong direction ranks them badly. The law is strict at the top end.

| Target E[τ] | Alignment needed |
|---|---|
| 0.5 | 0.707 |
| 0.8 | 0.951 |
| 0.9 | 0.988 |
| 0.95 | 0.997 |

**Proof.** Kendall's τ is the average over pairs of 2·1[pair concordant] − 1, so its expectation is the average pairwise concordance probability, whatever the dependence between pairs. To first order, the true and model gaps between checkpoints i and j are ε⟨g, w⟩ and ε⟨ĝ, w⟩ with w = u_i − u_j ~ N(0, 2Σ). These are jointly Gaussian with correlation ρ. For a centred bivariate Gaussian with correlation ρ, the probability that both coordinates share a sign is 1/2 + arcsin(ρ)/π (Sheppard's orthant formula, also known as Greiner's relation). Substituting gives the law. Independent noise of variance σ² on each model score adds 2σ² to the variance of the model gap, which rescales the correlation by √(S/(S+σ²)). ∎

For the softmax tilt π_θ(a|s) ∝ μ(a|s)·exp(θ(s,a)) used in the tabular toys, g(s,a) = d^μ(s)·μ(a|s)·A^μ(s,a)/(1−γ) and ĝ uses d̂^μ and Â^μ. A finite-difference check matched this formula to six decimals.

**Evidence** (`arcsin_law_toy.py`, `log_arcsin_law.txt`). Sixty corrupted tabular models with ρ from 0.14 to 0.99, twelve checkpoints per draw, forty draws per model.
- Predicted and measured τ correlated at 0.995. The mean gap was 0.017, below the mean sampling error of 0.021.
- With a random anisotropic Σ, the mean gap was 0.020 and the correlation 0.992.
- With noisy model scores, the attenuated law held (mean gaps 0.024 and 0.026, correlations 0.985 and 0.947).
- The law kept holding at ε = 0.05, 0.2 and 0.5 (mean gaps 0.027, 0.016, 0.019). The reason is in the next paragraph.

**Why the tabular law reaches large ε** (`wmrank/experiments/x4_tabular_curvature.py`, `log_x4_tabular_curvature.txt`). Split the change in J along the family into the linear term ε⟨u, g⟩, the term L(θ) = Σ_s d^μ(s) Σ_a (π_θ − μ)(a|s) Q^μ(s,a)/(1−γ), and the rest. L is first order in the policy and exact in θ, so it carries the curvature of the softmax map. The rest comes from the occupancy shift. At ε = 0.5, 26% of the score spread is nonlinear in θ, but only 4% lies outside L. At ε = 2 the figures are 77% and 15%. True and model scores pass the same nonlinear policy change through a fixed linear functional (d^μQ^μ and d̂^μQ̂^μ), so their correlation stays near ρ. Across 30 models and ε from 0.05 to 4, the mean gap between measured τ and arcsin ρ stayed between 0.017 and 0.030, and the gap to the arcsin of corr(L, L̂) stayed between 0.009 and 0.014.

**Meaning.** Curvature that comes from the policy parameterization is shared by the true and model scores and does little harm. Curvature of J in the policy itself, which comes from occupancy shift, is what limits the law. The tabular MDPs have dense random transitions and γ = 0.9, so their occupancy curvature is small. A system whose closed-loop dynamics change with the policy behaves differently (see X0 below).

**Limits.** The law is first order in ε, and it assumes Gaussian perturbations around one base policy. Checkpoints from a real training run are neither, so the spec tests how far the law extends to them.

---

## Result 2. What perfect local ranking requires

**Statement.** ρ = 1 if and only if Σ^{1/2}(ĝ − κg) = 0 for some κ > 0. For the softmax tilt with isotropic Σ this reads

$$\hat d^\mu(s)\,\hat A^\mu(s,a) = \kappa\, d^\mu(s)\,A^\mu(s,a) \quad \text{wherever } \mu(a\mid s) > 0 .$$

**Meaning.** The condition constrains a product. A model may overestimate advantages at a state and still rank perfectly, provided it visits that state proportionally less. Occupancy errors can cancel advantage errors. The uniform-gain condition of Result 3 (correct visitation and Â = κA everywhere) is one way to meet it, and it is sufficient without being necessary.

**Decomposition.** Write ĝ = g_adv + g_occ with g_adv(s,a) = d^μ(s)μ(a|s)Â^μ(s,a) and g_occ(s,a) = (d̂^μ − d^μ)(s)μ(a|s)Â^μ(s,a). The first term carries advantage error at the states μ visits, and the second carries visitation error weighted by the model's advantages. This is Theorem 1 of Result 3 at the level of gradients, and it tells you which of the two to fix.

**Proof.** Equality in Cauchy-Schwarz under the Σ inner product. ∎

**Evidence.** Indirect so far: Result 1's toy covers a wide range of ρ. A dedicated test with compensating errors has not been run (spec experiment X3).

---

## Result 3. The pairwise contrast identity (derivation A)

**Statement.** For any pair of policies π, μ and any world model that starts from the real initial distribution,

$$(1-\gamma)(\hat\Delta-\Delta)=\mathbb{E}_{s\sim d^{\pi}}\big[\hat A(s)-A(s)\big]+\sum_{s}\big(\hat d^{\pi}(s)-d^{\pi}(s)\big)\hat A(s),$$

where A(s) = Σ_a (π(a|s) − μ(a|s)) Q^μ(s,a) and Â(s) is the same with Q̂^μ.

**Meaning.** The error on a score gap comes only from states where the two policies act differently (disagreement states), through action contrasts there and through how often the model reaches them. Errors that shift every action's value equally at a state cancel. Result 1 is this identity linearized around μ and averaged over random perturbation directions.

**Proof.** Apply the performance difference lemma (Kakade and Langford, 2002) in the real process and in the model, subtract, and add and subtract the average of Â under d^π. ∎

**Corollaries.**
1. *Uniform gain.* If the model's action values are κQ^μ plus an action-independent term at every disagreement state and visitation is correct there, Δ̂ = κΔ for every pair.
2. *Uneven gain.* If the gain varies by state, (1−γ)Δ̂ = E_{d^π}[κ(s)A(s)], so mistakes favour the policy whose advantage lies in high-gain states. Prediction for video models: they favour policies that win in visually obvious situations over those that win where friction or mass decide the outcome.
3. *Rollout cost.* With n rollouts per policy, the rollouts needed for a given error rate scale as (σ̂/Δ̂)², where σ̂ is the spread of returns in the model. Under uniform gain this grows like 1/κ² only if σ̂ is unchanged, and in the toys σ̂ shrank along with the gaps.

**Diagnostics.** Contrast alignment ρ_C (weighted correlation of centred model and true action values at disagreement states) and gain κ̂ (the weighted regression slope). Both can be estimated from pairs of rollouts that differ only in their first action.

**Evidence** (`ranking_toy*.py`, `ranking_seeds.py`).
- The identity held to 1e-15 on every pair.
- Over five MDPs with 200 corrupted models each, ρ_C had Spearman correlation +0.85 with τ under exact evaluation, against −0.61 for one-step error and −0.31 for per-policy value error. Under noisy evaluation, κ̂ was the best predictor (+0.90).
- With action effects shrunk on half the states, every mistake but a handful favoured the policy that improved in the intact half (for example 16 of 18 one way, 0 of 31 the other, in the first MDP).
- At gains 1.0, 0.4 and 0.1, the rollouts needed for mean τ ≥ 0.8 were 100, 300 and 3,000, so they grew more slowly than 1/κ².
- At matched one-step error, moving error from shared shifts to contrast shrinkage raised τ from 0.911 to 0.978.

**Limits.** The worst-case bound derived from the identity is looser than the relative bound in arXiv 2611.01139. The data-allocation rule derived from the identity gave small gains (0.875 to 0.909 in the localized regime, wins on 4 of 5 MDPs) and none when policies disagree at most states. The specific 50/50 mixture rule I derived was not the best allocation.

---

## Result 4. How rankings change while the model trains

**Setting.** A linear world model x' ≈ W[x; a] trained by full-batch gradient descent on squared error from W(0) = 0, with step size η and ηλ_max < 1. Policies differ by action offsets, so J(π) − J(μ) = cᵀB(b_π − b_μ) in the linear-Gaussian toy.

**4a. Per-direction gains.** Gradient descent gives W(t) = W_ls(I − (I − ηΣ_in)^t), where Σ_in is the input covariance and W_ls the least-squares solution. Along eigendirection k the gain is κ_k(t) = 1 − (1 − ηλ_k)^t. Action directions the data barely excites have small λ_k and are learned last.

**4b. Reversal bound.** For a pair whose action difference is u, the model gap is the exponential sum f(t) = Σ_k δ_k(1 − e^{−r_k t}), with δ_k = (cᵀW_ls q_k)(q_kᵀu) and r_k = −ln(1 − ηλ_k). Order the contributions δ_k from fastest to slowest mode and let V be the number of sign changes in that sequence. Then the number of times the pair flips during training satisfies

$$\#\text{flips} \le V + \mathbb{1}[\operatorname{sign}\delta_{\text{slowest}} = \operatorname{sign}\Delta] - 1 \le V .$$

If every mode agrees in sign, the pair never flips. *Proof:* Laguerre's rule of signs bounds the real zeros of Σ a_j e^{λ_j t} by the sign changes of its coefficients ordered by exponent. Here the coefficients are (−δ_fastest, …, −δ_slowest, Δ), and t = 0 is already a zero.

**4c. Early ranking.** For small t, f(t) ≈ t·Σ_k r_k δ_k, so early in training the model ranks pairs by their gap weighted by how strongly the data excites each direction.

**4d. Crossing time.** A pair that loses on a fast direction and wins on a slow one starts misranked and flips once, at t* ≈ ln(δ_slow/Δ)/r_slow. Since r_slow ≈ ηλ_slow, the misranked period shrinks in proportion to the data variance in the slow direction.

**4e. Validation loss misses the slow directions.** Excess training loss is ½Σ_k λ_k(1 − κ_k(t))²‖W_ls q_k‖². A mode with small λ_k adds almost nothing to the loss and still carries its full weight in the ranking. Loss converges at the fast rates and ranking at the slow rates.

**4f. Arcsin law over training.** E[τ(t)] = (2/π) arcsin(cos_{Σ_e}(v̂(t), v)), where v = Bᵀc, v̂(t) is the same from the model at step t, and Σ_e is the covariance of checkpoint offsets.

**Evidence** (`dynamics_toy.py`, `log_dynamics.txt`). Eight state dimensions, four action dimensions with data variances (1, 0.3, 0.02, 0.005).
- Measured per-dimension gains matched 1 − (1 − ησ²)^t to two decimals early in training. Late gains settled at W_ls (for example 1.035 on the slowest dimension, from finite-sample error).
- Of 2,000 random pairs, 776 flipped at least once and none broke the bound. The most flips observed was 3.
- Crossing times were 159, 41 and 10 steps against predicted 162, 40 and 10, as slow-direction variance went from 0.005 to 0.02 to 0.08.
- Excess validation loss was under 1% of its starting value by step 5, when τ was 0.31. τ first exceeded 0.9 at step 475.
- The arcsin prediction tracked τ through training (0.862 against 0.860 at step 319, and 0.992 against 0.990 at convergence). At step 3 the gap was 0.09, inside the noise of one 40-policy sample.

**Two-layer linear models** (`wmrank/experiments/x6_deep_linear.py`, `log_x6_deep_linear.txt`). Same system and data, with W = W₂W₁ (hidden width 16) trained by full-batch gradient descent from four initialization scales. The one-layer path on the same 2,000 pairs flipped 35.8% of them and never broke the bound. The two-layer models flipped 71.5% to 92.2% of pairs, and 0.8% to 2.8% of pairs flipped more often than the one-layer bound allows (at most 5 flips, against a largest bound of 9). All models ended at the same ranking (E[τ] = 0.983). Deep linear networks learn each mode along a sigmoid with a mode-specific delay (Saxe et al., 2014), so the gap is no longer an exponential sum and Laguerre's rule does not apply. Thus the bound is specific to one-layer gradient descent, and in a deeper model reversals during training are the common case.

**Limits.** Linear dynamics, squared loss, plain gradient descent. Adam and nonlinear dynamics are untested, and for deep networks the bound fails as described above.

---

## Result 5. A data-collection rule for evaluator models

**Statement.** In the linear-Gaussian setting with N samples, independent action noise with covariance Σ_a, and noise σ_w², the model's action gradient has error covariance (σ_w²‖c‖²/N)Σ_a⁻¹. The expected squared error on checkpoint gaps is proportional to tr(Σ_e Σ_a⁻¹). Under a fixed noise budget tr(Σ_a) = b, the minimizer is

$$\Sigma_a^\star = \frac{b}{\operatorname{tr}\Sigma_e^{1/2}}\,\Sigma_e^{1/2}, \qquad \min = \frac{(\operatorname{tr}\Sigma_e^{1/2})^2}{b}.$$

Isotropic noise and noise matched to the checkpoints (Σ_a ∝ Σ_e) both give m·tr(Σ_e)/b, where m is the action dimension. The improvement factor m·tr(Σ_e)/(tr Σ_e^{1/2})² is at least one by Cauchy-Schwarz, with equality only when Σ_e ∝ I.

**Meaning.** Excite each action direction in proportion to the square root of how much the candidate checkpoints differ along it. Copying the checkpoints' own spread is no better than isotropic noise on this criterion.

**Evidence** (`design_toy.py`, `log_design.txt`). Spread (9, 1, 0.1, 0.01), N = 60, 1,500 datasets per design, equal budgets.

| Design | tr(Σ_e Σ_a⁻¹) | Mean τ |
|---|---|---|
| Square root | 4.88 | 0.928 ± 0.003 |
| Isotropic | 10.11 | 0.906 ± 0.004 |
| Matched | 10.11 | 0.866 ± 0.003 |
| Inverse square root | 101.59 | 0.737 ± 0.009 |

The arcsin law applied to each fitted model's realized alignment matched the measured τ to within 0.001 in all four rows. The closed-form τ estimate built from the trace ran low by 0.01 to 0.10. Matched scored below isotropic although the trace criterion ties them. The trace counts all error on the gaps, but an error along the signal direction only rescales the model's gradient and leaves the ranking alone. Keeping only the error component orthogonal to Σ_e^{1/2}v gives predictions of 0.905, 0.873, 0.928 and 0.774 for the four rows, against measured 0.906, 0.866, 0.928 and 0.737 (`wmrank/experiments/x7_design_orthogonal.py`, `log_x7_design_orthogonal.txt`).

**Limits.** Linear-Gaussian, actions independent of states, finite-data error only. In a nonlinear system, exploration noise also changes which states get visited.

---

## Result 6. A global lemma for mixture-closed classes

**Statement.** Let M be a set of policies closed under trajectory-level mixtures (flip a coin at the start, then run one member). J and Ĵ are both affine on M. If they order every pair in M the same way and J is not constant, then Ĵ = κJ + c on M with κ > 0.

**Meaning.** Ranking every mixture correctly is equivalent to the model's scores being a positive affine transform of the true ones. Ranking the base policies correctly is weaker. In the toy, a model with τ = 1 on six base policies had τ = 0.967 on 3,000 of their mixtures.

**Proof.** Take a, b ∈ M with J(a) > J(b). For x with J(x) between them, the mixture z = αa + (1−α)b with α = (J(x) − J(b))/(J(a) − J(b)) has J(z) = J(x), so Ĵ(z) = Ĵ(x), which forces the normalized scores to agree at x. Points outside the interval are mixed with a or b to bring them inside, and affinity carries the equality back. This is the uniqueness argument behind von Neumann-Morgenstern utility. ∎

**Status.** A known argument in a new setting. Useful for framing, too thin to be a contribution by itself.

---

## Result 7. Context-limited world models (derivation D)

**Setting.** A hidden variable θ (for example friction) is drawn once per episode. Observations carry a time index, and given θ the observation-action process is Markov (assumption A1). A world model with context k predicts the next observation from the last k observations, the actions between them, and the current action.

**7a. Window posterior.** The Bayes-optimal k-context model trained on data from a policy β predicts

$$\hat P(o'\mid w,a)=\sum_\theta P_\beta(\theta\mid w)\,P_\theta(o'\mid o,a).$$

**7b. Memory has no value in the model.** The simulator forgets evidence older than its window. At a decision that should use such evidence, the model's action contrast has gain 0 under a symmetric prior and negative gain under an asymmetric one. In the toy with prior 0.3, the true contrast after seeing a slip was +0.353 and the model's was −0.240 (gain −0.68).

**7c. Threshold.** In a probe-then-grasp task with G blank steps between the evidence and the decision, the model ranks the adaptive policy above fixed ones if and only if k ≥ G + 2. Below the threshold, Ĵ(adaptive) = (s_hi + s_lo)/2 − c, which sits below Ĵ(fixed) = J(fixed). Checked exactly for G = 0 to 6.

**7d. Expert data.** If the data come from an adaptive expert, the model reads the grip action itself as evidence about θ, so every grip gets the expert's success rate. Fixed policies are inflated (0.794 against a true 0.600), the adaptive policy is not, and τ fell to 0.00. This is the auto-suggestive delusion described by Ortega et al. (2021) applied to policy evaluation.

**Meaning for the paper.** Result 7 is one mechanism that drives ρ toward zero or below along perturbation directions that use memory. It fits as an appendix case study.

**Evidence** (`hidden_variable_toy.py`, `log_hidden_variable.txt`). Exact enumeration, infinite data. With random data and G = 4, τ was −0.05 for k ≤ 5 and 1.00 for k ≥ 6.

**Open.** A bound on the expert-data bias through I(θ; A | W) was proposed and never derived.

---

## Estimator validation (X0)

**Setting** (`wmrank/experiments/x0.py`, `log_x0_estimators.txt`). A linear-quadratic system with 12 states, 4 actions, horizon 300 and 50 fixed initial states. Policies are linear feedback laws, and the perturbation family lives in a 32-dimensional random subspace of the gain matrix, as planned for MuJoCo. True and model gradients have closed forms. Forty model systems with corrupted dynamics give an exact alignment ρ from −0.16 to 0.99, and the models sample process noise at four levels.

**Findings.**
- Antithetic finite differences recover the true gradient to a relative error of 7e-7 at h = 0.1ε.
- With common random numbers and one rollout per initial state, the debiased cosine has mean absolute error 0.003 against the exact ρ, 90th percentile 0.009 and maximum 0.021. Without common random numbers the model gradient is useless (relative error 92).
- On a 400-policy pool, arcsin of the exact ρ matches measured E[τ] with r = 0.986 and slope 0.97. Independent rollout noise lowers τ, and the noise correction removes most of that effect (mean gap 0.148 uncorrected, 0.044 corrected). With common random numbers shared across policies the correction is close to one.
- A 400-policy pool alone puts a sampling error of 0.015 to 0.033 on its τ (simulated for Gaussian scores), and all models share the pool. The mean gap of about 0.03 that remains in the linear regime is this floor.
- Raising ε until the nonlinear part is half of the score spread raises the gap to 0.061. At a nonlinear share of 1 it reaches 0.147, where some perturbed closed loops become unstable. In this system the policy changes its own state distribution, so curvature reaches the scores at smaller ε than in the tabular toys.
- Estimating ρ from M of the 32 directions is crude. The mean error is 0.30 at M = 4 and 0.10 at M = 16.

**Rough returns** (`wmrank/experiments/x0_smoothed.py`, `log_x0_smoothed.txt`, `log_x0_smoothed_compare.txt`). MuJoCo returns are rough at small parameter scales, so X1 uses the Gaussian-smoothed gradient at the family's own scale ε. This gradient is the best linear predictor of J across the family. To test it, a deterministic rough term was added to the LQ scores, with amplitude 0, 0.5 or 1 times the spread of the linear part. The prediction uses the effective alignment ρ_eff = ε²⟨g, ĝ⟩/(sd J · sd Ĵ), with the inner product taken across independent halves of the samples. Roughness then enters as attenuation. At 256 antithetic pairs per side, fitting the linear predictor by least squares gave mean gaps of 0.020 to 0.030 at every roughness level, which is the pool floor. The Stein average Σ z·Δ/ε on the same samples and models gave 0.054 to 0.063. With 64 pairs it gave 0.096 to 0.197. Arcsin of the exact smooth ρ, which ignores roughness, missed by up to 0.18.

**Meaning.** The planned estimators recover ρ well within the 0.05 tolerance of decision point 0. The settings carried into X1 are least-squares smoothed gradients from 256 antithetic pairs on each side, common random numbers in the model, and ρ_eff as the prediction. Thus the estimator stage of the spec is passed on 29 November, four days before decision point 0.

---

## X1 pilot on HalfCheetah (29 and 30 November)

**Setting** (`wmrank/experiments/x1.py`, `wmrank/configs/x1_halfcheetah_clamp.json`, analysis in `wmrank/experiments/x1_decompose.py`, `log_x1_halfcheetah_pilot.txt`). Base policy is the SAC checkpoint at 100k steps (300-step return 1,039 against 7,879 at the end of training). The family perturbs the policy's final layer in a 32-dimensional random subspace at scale ε. Sixteen ensembles of five MLPs come from six data sources, with early-stopped snapshots and corruptions. Model rollouts are clamped to the training data's observation range widened by 10%. Without the clamp, rollouts diverged for some policies in five of the sixteen models. The numbers below come from the rerun of 30 November, after the reset fix listed under corrections.

**Roughness.** HalfCheetah returns are rough in the policy parameters, and the roughness is deterministic chaos. At ε = 0.01 none of the score variance across the family is linear, and the linear share peaks near ε = 0.1 at 0.38. The pilot uses ε = 0.1 and 50 initial states. A model with the exact smoothed gradient would reach τ ≈ 0.46 on this family. (The comparison with 200 initial states and with a 100-step horizon was run before the reset fix. The fix moved the share at ε = 0.1 by 0.02, so that choice should stand.)

**Finite-ε predictor.** The gradient alignment is the ε → 0 limit of the correlation between true and model scores across the family. At finite ε the predictor uses that correlation itself. Each model is scored at the 512 policies of the true gradient sample, with common random numbers, and E[τ] is predicted as (2/π) arcsin of the correlation with the true scores there. It needs no real evaluations beyond those already spent on the gradient. Meaning. Any shared nonlinear structure in the scores counts toward ranking quality, which the gradient alignment cannot see.

**Findings.**
- The finite-ε predictor tracks measured τ with r = 0.975, slope 0.82 and mean gap 0.041. The gradient predictors are miscalibrated in opposite directions. ρ_eff assumes the nonlinear parts of true and model scores are uncorrelated and under-predicts (slope 1.70). The plain cosine assumes they are as aligned as the linear parts and over-predicts (slope 0.58). Across models the two parts' alignments correlate at 0.67, and the nonlinear part is the weaker one.
- The finite-ε slope sits inside the range expected from sampling alone. Predicting one half of the pool from the other half gives slopes between 0.73 and 1.19 and a median gap of 0.044. All models share the one true sample, so its sampling error moves every prediction together and appears as a slope error.
- On the pool's own policies, the arcsin of the score correlation matches measured τ with slope 0.99 and mean gap 0.012. Correlation and τ come from the same policies here, so this confirms the arcsin form (the scores behave as bivariate Gaussian) without being a prediction.
- For ordering models, the Spearman correlation with τ is 0.98 [0.90, 1.00] for the finite-ε predictor, 0.90 for the cosine, 0.92 for ρ_eff, 0.86 for value error and 0.54 for one-step error. Intervals come from a bootstrap over the six data sources. The finite-ε advantage over value error has interval [0.00, 0.40], and the cosine's advantage includes zero.

**Meaning.** On a neural zoo, ranking quality is the arcsin of the score correlation across the checkpoint family, as the bivariate Gaussian argument behind R1 says, and that correlation can be estimated from the real evaluations already spent on the true gradient. The gradient alignment ranks models but misstates τ on HalfCheetah, because scores can be measured only at a step where most of their variance is nonlinear. A single true sample cannot pin the calibration slope to within 0.15, so H1's calibration criterion needs a larger true sample or a second independent one. Thus the pilot passes decision point 1 (r = 0.975 for the finite-ε predictor and 0.951 for ρ_eff, against 0.8), and calibration at finite ε is within sampling error but not yet tested at the precision H1 asks for.

---

## Side results kept out of the paper

**Normal and tangent split of compounding error (derivation B).** In the linear case, gradient descent leaves the component of the weights normal to the data manifold at its initial value, and noise projected onto the normal directions gives W* = A·P_T. Training with injected noise cut off-manifold amplification from 2.29 to about 0.4 and stopped 60-step rollouts from diverging. Normal-projected noise beat isotropic noise in one seed and tied across five. Mostly prior work on noise injection. Dropped. (`manifold_*.py`)

**Action-correlated distractors (derivation C).** If an operator's action and a distractor share a cause c, regression on (o, a) learns a spurious action effect D·Cov(c, a | o)·Var(a | o)⁻¹, and a label-free latent-action model mixes in the distractor as the correlation grows (alignment 0.63 to 0.99). Regressing on the action innovation as an instrument removed the spurious effect at every confounding strength tested (in the worst case, from 1.40 to 0.008). A known tool in a new place. Possible short separate paper. (`lam_toy.py`)

## Corrections made along the way

- "Rollout cost grows as 1/κ²" was overstated, because the model's return spread shrinks too. Corrected to (σ̂/Δ̂)².
- Several "untouched problem" claims were wrong once checked against arXiv 2611.01139, 2607.10362 and others.
- The normal-projected rollout advantage seen in one seed did not replicate.
- The derived 50/50 allocation rule lost to simpler allocations, and allocation gains shrank across five MDPs.
- The theory at the stage of Result 3 alone was judged too generic for ICML, which led to Results 1, 2 and 4 to 6.
- The X1 true scores of 29 November carried history noise. `Task.returns` reused environments and reset them with `set_state` only, which kept the previous episode's solver warm-start, and the chaotic dynamics amplified it. At the same 400 pool policies the old and corrected scores correlate at 0.976 (about 2% of the variance was noise). Fixed with a full data reset before each rollout. The pilot was rerun, and its conclusions held.
- The pilot write-up of 29 November presented the arcsin of the pool score correlation (r = 0.993) as a prediction of τ. Both come from the same policies, so it tests the arcsin form only. The out-of-sample version is the finite-ε predictor.

## Evidence ledger

| Claim | Status | Script | Log |
|---|---|---|---|
| R1 arcsin law | proved; toy match | `arcsin_law_toy.py` | `log_arcsin_law.txt` |
| R1 noise attenuation | proved; toy match | `arcsin_law_toy.py` | `log_arcsin_law.txt` |
| R2 characterization | proved; no dedicated test | none yet | none |
| R3 identity and corollaries | proved; toy match, 5 MDPs | `ranking_toy*.py`, `ranking_seeds.py` | `log_ranking_*.txt` |
| R4 gains, bound, crossing, loss gap | proved for linear GD; toy match | `dynamics_toy.py` | `log_dynamics.txt` |
| R4 bound in a two-layer linear model | fails on 0.8% to 2.8% of pairs; reversals far more common | `wmrank/experiments/x6_deep_linear.py` | `log_x6_deep_linear.txt` |
| R5 square-root design | derived; toy ordering matches | `design_toy.py` | `log_design.txt` |
| R6 mixture lemma | proved; toy illustration | `design_toy.py` | `log_design.txt` |
| R7 context threshold and expert bias | derived; exact toy match | `hidden_variable_toy.py` | `log_hidden_variable.txt` |
| R1 at large ε in the tabular toy | curvature sits in the softmax map; gap ≤ 0.03 up to ε = 4 | `wmrank/experiments/x4_tabular_curvature.py` | `log_x4_tabular_curvature.txt` |
| R5 matched below isotropic | explained by the error component orthogonal to the signal | `wmrank/experiments/x7_design_orthogonal.py` | `log_x7_design_orthogonal.txt` |
| X0 estimators on LQ | passed; debiased cosine max error 0.021 | `wmrank/experiments/x0.py` | `log_x0_estimators.txt` |
| X0 smoothed gradients, rough returns | least squares at 256 pairs reaches the pool floor | `wmrank/experiments/x0_smoothed.py` | `log_x0_smoothed.txt`, `log_x0_smoothed_compare.txt` |
| X1 HalfCheetah pilot, 16 models | finite-ε predictor r = 0.975, slope 0.82 (within sampling error); gradient predictors rank models but miscalibrated (slopes 1.70, 0.58) | `wmrank/experiments/x1.py`, `x1_decompose.py` | `log_x1_halfcheetah_pilot.txt`, `runs/x1/HalfCheetah-v5/log.txt` |
| B, C | toy checks only; dropped | `manifold_*.py`, `lam_toy.py` | `log_manifold_*.txt`, `log_lam_toy.txt` |

## Open questions

1. (Answered 27 November, see Result 1.) The tabular law reaches large ε because its curvature sits in the softmax map, which the true and model scores share.
2. (Answered 27 November, see Result 5.) Matched noise scores below isotropic noise because the trace criterion also counts error along the signal direction, which does not affect ranking.
3. Does Result 4 survive Adam and nonlinear dynamics? For two-layer linear models the bound fails on a few percent of pairs (27 November). What bound, if any, holds for sigmoidal mode dynamics?
4. Can ρ be estimated cheaply on a real system, from a handful of real directional comparisons, accurately enough to predict τ?
5. Can the contrast form be combined with the shared-error subtraction of arXiv 2611.01139 into a bound that is both tight and contrast-sensitive?
6. Is there a training loss that raises ρ directly, for example a model-gradient alignment term restricted to the checkpoint subspace?
