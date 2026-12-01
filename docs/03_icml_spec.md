# Research spec: ranking fidelity of world models is gradient alignment

Target: ICML 2027. Abstract due Thursday 14 January 2027 and full paper due Friday 22 January 2027, both anywhere on earth, with the conference in Rio de Janeiro. These dates come from a November 2026 search, so recheck them against the official call. This spec replaces the 24 November spec, which planned a 14-week study of video world models around contrast alignment. That plan does not fit eight weeks. Its video-model phases move to the stretch goals and to follow-up work.

## 1. Goal

We want to show, on learned neural world models, that the expected rank correlation between model and true scores of nearby checkpoints is (2/π) arcsin of the alignment between the model's policy gradient and the true one. We also want to show that the training-dynamics and data-collection consequences of that law hold outside the linear toy. The theory and the exact toy checks exist (see `01_results.md`). What the paper lacks is evidence on neural models.

The paper's contributions, in the order a reader meets them:

1. **The arcsin law** (R1), with the rollout-noise correction, and its exact condition for perfect local ranking (R2).
2. **The finite-gap identity** (R3) that links the law to action contrasts at disagreement states.
3. **Training dynamics of rankings** (R4): which directions are learned last, a bound on reversals, the crossing time, and why validation loss converges long before rankings do.
4. **A derived data-collection rule** (R5): exploration noise proportional to the square root of the checkpoint spread.
5. **Experiments** on three MuJoCo tasks with a zoo of about forty world models each, plus a small memory task for R7 in the appendix.

## 2. Scope

| In the main paper | In the appendix | Left out |
|---|---|---|
| R1, R2, R3, R4, R5, X0 to X7 | Full proofs, tabular and linear toys, R6, R7 with X8, stretch results | Derivation B (prior work), derivation C (separate short paper if pursued) |

The paper claims results for checkpoint families near a base policy, which is the checkpoint-selection use case. It tests how far the law extends to real training-run checkpoints (X4) and reports that range without claiming more.

## 3. Hypotheses

| | Hypothesis | Supports it | Refutes it |
|---|---|---|---|
| H1 | Measured τ on local checkpoint families matches (2/π) arcsin ρ̂, with ρ̂ estimated from gradients on separate rollouts | Across all models and tasks, Pearson r between predicted and measured τ of 0.9 or more, calibration slope within 0.15 of one | r below 0.7 on the confirmatory tasks |
| H2 | ρ̂ predicts ranking quality across models better than standard world-model metrics | Spearman correlation of ρ̂ with τ exceeds that of the best baseline, bootstrap interval excluding zero | Interval includes zero on two of three tasks |
| H3 | Gradient alignment under the model's own occupancy predicts τ better than alignment under real occupancy | Spearman difference above zero on two of three tasks | No difference on any task |
| H4 | With a fixed rollout budget, measured τ follows the noise-attenuated law | Mean gap between predicted and measured τ within two standard errors at every budget | Systematic gap above 0.05 |
| H5 | During world-model training, validation loss converges before τ, and the misranking period of a pair scales as one over the data variance in its slow direction | Lag present in all three tasks; log-log slope of crossing time on variance between −1.5 and −0.5 | No lag, or slope outside that range |
| H6 | Square-root exploration noise gives higher τ than isotropic noise at equal budget | Difference above zero with bootstrap interval excluding zero on two of three tasks | Difference at or below zero on two of three |

H1, H2 and H4 test R1. H3 tests R2's claim that occupancy matters. H5 tests R4 and H6 tests R5.

## 4. Testbeds

**T0. Exact systems.** The tabular MDPs and the linear-Gaussian system already in `code/`. Used for full verification in the appendix and for estimator validation (X0).

**T1. MuJoCo control, state-based (main testbed).** Gymnasium HalfCheetah-v5, Hopper-v5 and Walker2d-v5. HalfCheetah is the pilot because it has no early termination. Hopper and Walker2d add termination, which moves occupancy and exercises R2.

- *Policies.* One SAC run per task for one million steps, with 50 checkpoints saved. The base policy φ₀ is a mid-training checkpoint with clearly suboptimal return, so gradients are large. Evaluation uses the deterministic mean action.
- *Perturbation family.* Perturb the final layer of the policy's mean head inside a fixed random subspace of dimension p = 32 with an orthonormal basis P, so φ = φ₀ + εPz with z ~ N(0, I). Then Σ = PPᵀ and every gradient quantity reduces to a 32-dimensional vector. The step ε is set so that the true scores across the family have a spread of about 3% of |J(φ₀)|, which keeps the family in the first-order regime and the gaps measurable. X4 varies ε and the subspace.
- *True scores.* A fixed set of 50 initial states per task (common random numbers), horizon H = 300, undiscounted return. MuJoCo is deterministic given the initial state, so differences between policies have low variance.
- *World models.* Ensembles of five probabilistic MLPs (four hidden layers of 200 units) predicting state change and reward, with a learned termination head on Hopper and Walker2d. Rollouts start from the same 50 initial states and run for H = 300 steps.
- *Model zoo.* About forty models per task, chosen to span ρ from near zero to near one. Factors: data source (uniform random actions, early SAC replay, full SAC replay, base policy with exploration noise), data size (10k to 1M transitions), training length (several early-stopped snapshots), capacity (two sizes), and deliberate corruptions (action effects shrunk by κ ∈ {0.5, 0.2} in a random half of the action dimensions; action effects shrunk only in one region of state space, for R3 Corollary 2; noise on the reward head).

**T2. Memory task for R7 (appendix).** A small POMDP with a hidden friction variable, a probe action, G blank steps and a grip decision, built as a point-mass task or a gridworld with a time index. World models are GRU or transformer predictors with context window k from 1 to 10, trained on random and on expert data. CPU only.

**S1. Stretch: pixel latent model.** DreamerV3 on DeepMind Control cheetah-run and walker-walk. The world-model checkpoints from one Dreamer run form a natural zoo. Used only for X1 and X6, and only if T1 results are in by 24 December.

**S2. Stretch: manipulation.** A state-based ManiSkill3 or robosuite task with behaviour-cloning checkpoints and MLP world models, or a released action-conditioned video evaluator if one is usable. Used for X1 and for the direction-of-mistakes prediction of R3 Corollary 2. Only if compute and time remain after 7 January.

## 5. Estimators

**True gradient.** Antithetic finite differences in the subspace, with common random numbers:

$$\hat g_j = \frac{J(\varphi_0 + hP e_j) - J(\varphi_0 - hP e_j)}{2h}, \quad j = 1,\dots,p,$$

using the fixed initial-state set. Cost per gradient is 2p × 50 episodes, about one million environment steps at H = 300.

**Model gradient.** The same estimator inside the model, on the same initial states, so both sides share bias and step size. As a cross-check on a few models, backpropagation through the model rollout.

**What counts as the true score.** The target is the return averaged over the fixed initial-state set. MuJoCo and the evaluation policy are deterministic, so the true side then has no Monte Carlo noise, and the only error in the true gradient is finite-difference bias plus any roughness of the return in φ. Model rollouts sampled from a probabilistic ensemble do carry noise. Section 6 repeats the headline result on a fresh initial-state set to show it does not depend on the set chosen.

**Debiased alignment.** Noisy gradient estimates bias the cosine toward zero. Wherever a gradient is noisy (always on the model side when the ensemble is sampled), estimate it twice from independent halves a and b of the random numbers and use

$$\hat\rho = \frac{\tfrac12\big(\langle g_a, \hat g_b\rangle + \langle g_b, \hat g_a\rangle\big)}{\sqrt{\langle g_a, g_b\rangle\,\langle \hat g_a, \hat g_b\rangle}}.$$

Cross-half inner products are unbiased for squared norms. X0 checks this estimator against analytic gradients.

**Measured τ.** A pool of 400 perturbed policies per base, each scored once in the simulator and once in every model. E[τ] is the average Kendall τ over 500 random subsets of 20 policies from the pool. Every model reuses the same true scores.

**Noise correction for the prediction.** In general both sides carry Monte Carlo noise, and the predicted τ uses

$$\rho_{\text{eff}} = \hat\rho\,\sqrt{\frac{S}{S+\sigma^2}}\,\sqrt{\frac{\hat S}{\hat S+\hat\sigma^2}},$$

where S and Ŝ are the variances of true and model scores across the pool and σ², σ̂² are per-policy noise variances. With the fixed-set target above, σ² = 0 and the first factor is one. σ̂² comes from repeated sampling of the ensemble on the same initial states.

**Baselines for H2 and H3.**
- One-step prediction error on held-out base-policy data.
- Open-loop error over 50 steps.
- Per-policy value error |Ĵ − J|, averaged over the pool.
- Contrast alignment ρ_C and gain κ̂ from R3, estimated from paired rollouts that differ only in their first action.
- Gradient alignment under real occupancy, the expectation of ∇log π · Â over real states. This is the quantity closest to Abachi et al., and comparing it with ρ̂ tests H3.
- Value-equivalence error on the base policy.

## 6. Experiments

### X0. Estimator validation (week 1)

On a linear-quadratic control problem where g and ĝ have closed forms, check that the subspace estimator and the debiased cosine recover ρ to within 0.02 at the episode counts planned for T1. Also confirm that the noise correction reproduces measured τ on the T0 systems. *Output:* the episode counts and h used everywhere else. *Decision point 0, 3 December:* proceed if the debiased cosine error is below 0.05.

### X1. The arcsin law on neural world models (weeks 2 and 3)

For each task and each model in the zoo, compute ρ̂ and the noise-corrected prediction, and measure E[τ] on the pool. Repeat the headline comparison on a second, fresh set of 50 initial states. Settings are fixed on HalfCheetah and reused unchanged on Hopper and Walker2d, which serve as the confirmatory tasks. *Analysis:* predicted against measured τ, one point per model, with the arcsin curve; Pearson r, calibration slope and intercept, and mean absolute gap with bootstrap intervals over models. *Figure 1* is this plot for all three tasks. A second analysis asks how cheaply ρ can be estimated: recompute ρ̂ from only M ∈ {4, 8, 16} of the 32 subspace directions and report how the prediction error grows as M falls. This answers the reviewer who says the law needs the true gradient. *Decision point 1, 10 December:* on the HalfCheetah pilot with at least fifteen models, continue if r is 0.8 or more. Otherwise run the diagnosis in Section 9.

### X2. Which metric predicts ranking quality (week 3)

Across the zoo, Spearman correlation between each metric and measured τ, with intervals from 2,000 bootstrap resamples over models, and the difference between ρ̂ and the best baseline. *Table 1:* one row per metric, one column per task. Also report partial correlations controlling for one-step error, since a reviewer will ask whether ρ̂ only tracks overall model quality.

### X3. Compensating errors (week 6, small)

Build models that meet R2 with large errors. In T0, set the model's visitation and advantages so that d̂Â = κdA while one-step error is large, and compare with models of equal one-step error that break the condition. In HalfCheetah, shrink action effects in one region while raising the model's probability of leaving that region, tuned until ρ̂ returns near one. *Output:* a short figure showing τ follows ρ while one-step error and value error do not.

### X4. How far the law reaches (weeks 3 and 4)

Two sweeps. First, ε from the default up to ten times larger, on ten models per task. Record the ε at which the gap between prediction and measurement first exceeds 0.05. Second, real training-run checkpoints: take the 50 SAC checkpoints, estimate Σ as the covariance of their final-layer differences in parameter space, compute ρ̂ at the median checkpoint in that metric, and compare the prediction with measured τ over the real checkpoints. Also run a second-order check on T0 to explain why the tabular law held up to ε = 0.5. *Output:* a range-of-validity figure and an honest statement in the limitations.

### X5. Rollout budget (week 3)

For the same pools, score each policy in the model with n ∈ {1, 4, 16, 64, 256} rollouts drawn from different initial states and compare measured τ with the attenuated law. Derive the rollouts needed for a target τ from S and σ̂, and compare with the empirical requirement. This replaces hypothesis H2 of the old spec and connects R1 with R3 Corollary 3.

### X6. Training dynamics (weeks 4 and 5)

Four parts, in order of priority.

1. *Lag between loss and ranking.* For ten zoo models per task, save model snapshots on a log-spaced schedule. Record validation loss, ρ̂ and τ at each snapshot. Report the step where validation loss comes within 1% of its final excess and the step where τ comes within 0.05 of its final value.
2. *Order of learning.* Along the principal directions of the action data, measure the learned gain of the model's action Jacobian against the simulator's (MuJoCo finite differences on the control input), and check that directions with lower data variance converge later.
3. *Crossing time.* Collect data with exploration variance in one action direction scaled by 1, 2, 4 and 8, with the rest held fixed. Build policy pairs that lose on a fast direction and win along that one. Regress the logarithm of the misranking period on the logarithm of the variance. R4d predicts a slope of −1.
4. *Model selection.* Compare the world-model snapshot chosen by validation loss with the one chosen by ρ̂ and with one chosen by a ranking-aware validation loss (held-out error on action-perturbed pairs, weighted by Σ_e). Report τ at each chosen snapshot.

A deep linear network on the T0 linear system runs alongside, to see whether the reversal bound survives sigmoidal mode dynamics. That result goes in the appendix whichever way it comes out.

### X7. The data-collection rule (weeks 4 to 6)

Estimate Σ_e as the covariance across candidate checkpoints of their actions at states visited by the base policy. Collect world-model training data by running the base policy with additive Gaussian action noise under four designs with equal total variance: none, isotropic, matched (∝ Σ_e) and square root (∝ Σ_e^{1/2}). Train identical models, five seeds per design, and measure τ on a held-out pool. Report state coverage for each design, since exploration noise changes visitation in a nonlinear system. *Figure 4:* τ by design for each task.

### X8. Context-limited models (appendix, week 6)

On T2, test the k ≥ G + 2 threshold for G = 2, 4 and 6, the negative gain at memory-dependent decisions under an asymmetric prior, and the inflation of fixed policies under expert data. Neural predictors replace the exact Bayes model, so the threshold may blur, and the measured threshold is the result.

## 7. Analysis conventions

- A world model is the unit of analysis. Intervals come from bootstrap resampling over models (2,000 resamples). Models that share a data source are resampled together.
- Settings (ε, subspace, episode counts, H, pool size) are fixed on the HalfCheetah pilot and not changed for Hopper and Walker2d.
- Every figure reports how many models, policies and seeds it uses.
- Kendall τ is primary. MMRV and top-1 regret appear in the appendix, since checkpoint selection mostly cares about the top.

## 8. Timeline

| Week | Dates | Work | Decision point |
|---|---|---|---|
| 1 | 27 Nov to 3 Dec | Full proofs written for R1, R2, R4, R5, R6. Code skeleton (Section 11). SAC runs launched. X0 | 0, on 3 Dec |
| 2 | 4 to 10 Dec | HalfCheetah zoo, true-score pool, gradient estimates, X1 pilot | 1, on 10 Dec |
| 3 | 11 to 17 Dec | Hopper and Walker2d zoos, X1 confirmatory, X2, X5, first X4 sweep | |
| 4 | 18 to 24 Dec | X6 parts 1 and 2, X7 data collection, X4 real checkpoints | 2, on 24 Dec |
| 5 | 25 to 31 Dec | Holiday buffer. Long X6 and X7 runs in the background | |
| 6 | 1 to 7 Jan | X6 parts 3 and 4, X7 results, X3, X8, stretch S1 if decision point 2 was passed early | 3, on 7 Jan |
| 7 | 8 to 14 Jan | Writing: introduction, theory, experiments. Abstract submitted 14 Jan | |
| 8 | 15 to 22 Jan | Figures, appendix, related work, code clean-up. Paper submitted 22 Jan | |

**Decision point 2, 24 December.** X1, X2 and X5 done on all three tasks, and X6 part 1 showing the lag (or failing to). If X1 is in but nothing else is, cut X3, X8 and the stretch goals.

**Decision point 3, 7 January.** Experiments freeze. Anything unfinished goes to future work.

## 9. If something fails

- *X1 fails at decision point 1.* Check in this order: gradient noise (double the episodes and check the split-half agreement), nonlinearity (halve ε and check that J is close to linear along random directions), and non-Gaussian score distributions (compare the predicted pairwise concordance with the measured one directly, which needs only the bivariate distribution of gaps). If the law fails at every ε where scores are measurable, the paper becomes the theory with exact verification on T0 and T1's linearized regime, plus a section on where first-order prediction breaks. That version is weaker, and NeurIPS 2027 or a workshop would be a better target.
- *Returns are rough in φ.* Chaotic contact dynamics can make the return jagged at small scales, which ruins finite differences at small h. Pick h from a linearity check along random directions. If no h works, use Gaussian smoothing of the return (the evolution-strategies gradient) on both sides, and state that the law then applies to the smoothed score.
- *The zoo has too little spread in ρ.* MuJoCo MLP ensembles are often accurate enough to leave little spread. Use smaller datasets, longer horizons and more corruptions.
- *X7 shows nothing in MuJoCo.* Report the linear result and the null, and discuss the coverage confound.
- *X6 part 3 slope is off.* Check whether the slow direction stays slow under Adam, which rescales gradients by their history. Run plain SGD as a control.
- *Compute runs short.* Drop Walker2d, keep two tasks, and cut the zoo to thirty models per task.

## 10. Compute

Rough figures, to be revised after week 1.

| Item | Volume | Estimate |
|---|---|---|
| SAC runs | 3 tasks × 1M steps | about 15 GPU-hours |
| World-model zoo | 3 tasks × 40 ensembles | 60 to 120 GPU-hours |
| True scores and gradients | about 30M simulator steps per task | tens of CPU-core-hours |
| Model scores | 40 models × 400 policies × 50 rollouts × 300 steps per task | a few GPU-hours per task, batched |
| X6 snapshots and X7 seeds | about 100 extra model trainings | 30 to 60 GPU-hours |
| Stretch S1 | 2 DreamerV3 runs | 1 to 2 GPU-days each |

The core plan fits one GPU and a multi-core CPU over the eight weeks.

## 11. Code plan

```
wmrank/
  envs/       task wrappers, fixed initial-state sets, horizon handling
  policies/   SAC training, checkpoint saving, subspace perturbation families
  models/     ensemble MLP, training with snapshots, corruptions, data-collection designs
  rollout/    batched evaluation in the simulator and in models, common random numbers
  grads/      antithetic subspace estimator, backprop estimator, debiased cosine
  metrics/    baselines for X2, contrast diagnostics, Jacobian gains for X6
  analysis/   tau pools, arcsin predictions, noise correction, bootstrap, figures
  configs/    one file per experiment
toys/         the existing scripts from code/, unchanged
```

Everything the paper reports should come from a config and a seed, so each figure can be regenerated from one command.

## 12. Deliverables

The ICML submission, the code release, the zoo of world models with their true and model score pools (small enough to release), and the toy scripts as an appendix artifact.

## 13. Open decisions

- [ ] Perturbation family: final-layer subspace (default) or a random subspace of all policy parameters
- [ ] Horizon: H = 300 (default), and whether to add H = 1000 as a robustness check
- [ ] Learned or known termination on Hopper and Walker2d
- [ ] Whether stretch S1 (DreamerV3) or S2 (manipulation) has priority if time allows
- [ ] Whether R7 stays in the appendix or becomes a separate workshop paper
- [ ] Whether derivation C becomes a separate short paper
- [ ] Compute source and budget
- [ ] Co-authors and who owns which experiments

## 14. What we will not claim

That the arcsin law holds for arbitrary policy sets, that ρ can be measured without any real interaction, or that the data rule is optimal beyond the linear-Gaussian setting. The paper states each of these limits once, in its limitations section.
