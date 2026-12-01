# Prior work and novelty

Compiled from searches run between 23 and 25 November 2026. Recheck titles, authors and arXiv numbers before they go into a bibliography, since several are 2026 preprints that may have been revised.

## Novelty verdict by result

| Result | Closest prior work | What is new here | Verdict |
|---|---|---|---|
| R1 arcsin law | Sheppard/Greiner orthant formula (classical); EPIC and STARC compare reward functions with correlation-type distances; Abachi et al. (2020) and Model Gradient align model and true policy gradients as a training objective | An exact link from gradient alignment to expected rank correlation of world-model scores, with the model gradient taken under the model's own occupancy, plus the rollout-noise attenuation factor | Main contribution. No prior statement found. |
| R2 characterization | Value equivalence and proper value equivalence (Grimm et al. 2020, 2021) | The exact condition for local ranking, and the observation that occupancy errors can cancel advantage errors | New as stated, short |
| R3 contrast identity | Performance difference lemma (Kakade and Langford 2002); arXiv 2611.01139 bounds ranking error directly; PERP and Δ-OPE work with policy differences | The contrast form, the gain corollaries and the two diagnostics | Modest. Reviewers will call it a PDL corollary. Present it as the finite-gap companion of R1. |
| R4 training dynamics | Spectral analysis of gradient descent (textbook); Saxe et al. (2014); Laguerre's rule of signs (1883); CAER (arXiv 2608.30897) reports early/late crossovers empirically; arXiv 2607.01736 reports validation loss decoupling from closed-loop quality | A theory of ranking reversals during world-model training: the bound, the crossing time and the loss gap | New application of classical tools. Likely the result reviewers find most interesting. |
| R5 data rule | A-optimal design (Kiefer); behavior-policy design for policy evaluation (Hanna et al. 2017; arXiv 2301.13734; arXiv 2408.08706; arXiv 2605.15108; arXiv 2503.02735) | Applying design to the training data of a world model whose output is a ranking, and the square-root rule with the matched-equals-isotropic corollary | Thinnest claim. Keep it as the "derived fix" section. |
| R6 mixture lemma | von Neumann-Morgenstern uniqueness | None beyond the setting | Framing only |
| R7 context limits | Finite-memory POMDP theory (Kara and Yüksel); Bayes-adaptive MDPs; Ortega et al. (2021) on auto-suggestive delusions; memory benchmarks MBench and WorldMemBench; arXiv 2609.19135 on history-dependent logging | The k ≥ G + 2 threshold for ranking and the sign of the gain at memory-dependent decisions | Clean case study. Appendix or workshop paper. |

## Policy evaluation inside world models

- **World Models Need Not Be Right to Rank Policies Right: Relative Bounds and Audit Limits** (arXiv 2611.01139, 2026). Exact expression for a model's error on a score gap in per-step model errors, and a bound that subtracts error shared by both policies. Closest in question. It has no gradient alignment, no dynamics and no data rule. Its bound was tighter than ours in our toys. Cite early.
- **WorldGym** (arXiv 2506.00613), WorldEval, Ctrl-World, dWorldEval. Systems that score robot policies inside video world models and report rank agreement with real evaluations.
- **GigaWorld-1** (arXiv 2607.02642). Roadmap for world models as policy evaluators, with WMBench. States that what makes a reliable evaluator is poorly understood.
- **Pelican-Sim 1.0** (arXiv 2609.12036). Ranks five checkpoints from one training run inside a world model. Example of the checkpoint-ranking use case.
- **How Should World Models Be Evaluated for Embodied Decision-Making?** (arXiv 2606.15032). Position paper that puts policy ranking near the top of its evidence ladder and action fidelity below it. R1 and R3 give a formal link between the two levels.
- **Predicting Closed-Loop Performance of Latent World Models** (arXiv 2607.01736). Validation loss and multi-step error keep improving after closed-loop quality collapses. Empirical support for R4e.

## Comparing policies through their differences

- **Kakade and Langford** (2002). Performance difference lemma, the basis of R3.
- **PERP** (arXiv 2406.06856). Best-policy identification in tabular RL by estimating policy differences, at a cost set by disagreement states.
- **Δ-OPE** (arXiv 2405.10024). Lower-variance estimation of the difference between two similar policies.
- **PDAM** (arXiv 2303.00694). A performance difference lemma inside a learned model, used to train model and policy together.

## Action fidelity of world models

- **What-If World** (arXiv 2605.27589). Video models fail paired interventions, worst on hidden properties such as friction. R3 Corollary 2 predicts the effect on rankings.
- **CoCo** (arXiv 2608.04653), **DreamTrue** (arXiv 2610.12468), **AFFECT** (arXiv 2611.25980). Counterfactual or action-faithful post-training.
- **Does Your World Model Know Actions Have Consequences?** (arXiv 2611.15048). Action-consequence audits.
- **Counterfactual World Models** (arXiv 2611.24778). Action contrasts for counterfactual questions in JEPA models.
- **CAER** (arXiv 2608.30897). Reports an early-lead/late-lead crossover in rankings during training, which R4d explains.

## Decision-aware model learning

- **Value-aware model learning** (Farahmand et al., AISTATS 2017). Train the model on errors that change values.
- **Abachi et al.** (2020) and **Model Gradient** methods. Train the model so its policy gradient matches the true one. R1 says why that objective is the right one for ranking and what quantity it controls.
- **Value equivalence** and **proper value equivalence** (Grimm et al., 2020 and 2021). Models judged by the values they induce. R6 is the ranking analogue.
- The IADD-TR cosine diagnostic (from the November searches) reports gradient cosine as a model-quality diagnostic. Check its exact claim before citing.

## Comparing reward functions

- **EPIC** (Gleave et al., 2021), **STARC** (Skalse et al., 2024), **DARD**. Pseudometrics on reward functions built from correlations after canonicalization. Pearson correlation is invariant to positive scaling, the same invariance R1 has. These are the nearest analogues of R1 for rewards, and the paper should say plainly that R1 is the dynamics-model version with an exact rank-correlation consequence.

## Statistics and dynamics tools

- **Sheppard's orthant formula / Greiner's relation.** E[τ] = (2/π) arcsin(r) for bivariate Gaussians. Classical.
- **Laguerre's rule of signs** for exponential sums (1883).
- **Saxe, McClelland and Ganguli** (2014). Exact learning dynamics of deep linear networks, needed to extend R4.
- **Kiefer** on optimal design. A-optimality gives the square-root rule.

## Designing data for policy evaluation

- **Hanna et al.** (ICML 2017; JMLR 2024). Behavior policy search for lower-variance evaluation.
- **Efficient Policy Evaluation with Offline Data Informed Behavior Policy Design** (arXiv 2301.13734).
- arXiv 2408.08706. One behavior policy that reduces variance for many target policies at once.
- **Logging Policy Design for Off-Policy Evaluation** (Douglas and Persson, arXiv 2605.15108).
- **Clustered KL-barycenter design for policy evaluation** (arXiv 2503.02735).
All of these target Monte Carlo or importance-sampling estimators. None designs the data a world model is trained on.

## Context, memory and hidden variables

- **Control Theory of Predictability** (arXiv 2607.10362), arXiv 2406.13101 and arXiv 2609.17901. Context and predictability in world models.
- **MBench** and **WorldMemBench**. Memory benchmarks for world models.
- **Kara and Yüksel**. Finite-memory approximations of POMDPs.
- **Ortega et al.** (2021), "Shaking the foundations: delusions in sequence models for interaction and control". Actions treated as evidence by sequence models, the mechanism behind R7d. Added on 26 November, verify the reference.
- arXiv 2609.19135. Hardness results for evaluation under history-dependent logging policies.

## For the dropped side results

- Derivation B overlaps heavily with work on noise injection against compounding error in learned dynamics.
- Derivation C is instrumental-variable regression applied to latent-action models.
