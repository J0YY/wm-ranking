# Paper outline

Working draft for the ICML 2027 submission. Section lengths assume an eight-page main text, which should be checked against the 2027 call.

## Title options

1. Ranking Fidelity of World Models Is Gradient Alignment
2. An Arcsin Law for Ranking Policies in Learned World Models
3. When Do World Models Rank Policies Correctly? Alignment, Training Dynamics and Data Design

## Abstract draft

Robot teams increasingly rank policy checkpoints inside learned world models instead of on hardware. We ask when such a ranking can be trusted. For checkpoints near a base policy, we prove that the expected Kendall correlation between model and true scores equals (2/π) arcsin ρ, where ρ is the alignment between the policy gradient computed inside the model and the true policy gradient. Errors of scale do not matter, and only near-perfect alignment gives a high rank correlation, since τ = 0.9 needs ρ ≈ 0.99. The law gives an exact condition for perfect local ranking, under which errors in where the model goes can cancel errors in how it values actions. It also explains how rankings change while a world model trains. Action directions that the training data excites weakly are learned last, so validation loss converges long before rankings do, and we bound how often a pair of policies can swap order. The same analysis yields a rule for collecting training data, with exploration noise proportional to the square root of the spread of the checkpoints to be ranked. Experiments on [three MuJoCo tasks and N world models] test each prediction.

(The last sentence waits for results.)

## Contributions as the introduction will list them

1. An exact law for expected rank correlation of world-model scores near a base policy, with a rollout-noise correction (Section 3).
2. A necessary and sufficient condition for perfect local ranking, and a decomposition of misalignment into advantage error and visitation error (Section 3).
3. A theory of how rankings evolve during world-model training, with a reversal bound, a crossing time and an account of why validation loss is a poor stopping rule for evaluators (Section 4).
4. A data-collection rule derived from the law (Section 5).
5. Tests of each prediction on learned world models (Section 6).

## Sections

| § | Title | Pages | Content | Evidence |
|---|---|---|---|---|
| 1 | Introduction | 1 | The checkpoint-ranking use case (WorldGym, GigaWorld-1, Pelican-Sim). The question. The law in one sentence and Figure 1. Contributions | Figure 1 |
| 2 | Setup | 0.5 | Notation, perturbation families, what τ is averaged over | |
| 3 | The arcsin law | 1.5 | Theorem 1 with proof sketch. Corollary on rollout noise. Table of ρ needed for a target τ. Proposition on perfect ranking and the compensation example. Link to the contrast identity at finite gaps, stated briefly with the full version in Appendix C | Appendix A proofs, Appendix B toys |
| 4 | Training dynamics of rankings | 1.25 | Per-direction gains, reversal bound, early ranking by data-weighted gaps, crossing time, the loss gap | Figure 3 |
| 5 | Collecting data for an evaluator | 0.5 | The square-root rule and the corollary that matching the checkpoints is no better than isotropic noise | Figure 4 |
| 6 | Experiments | 2.25 | Testbed and zoo. Law on neural models (X1). Which metric predicts ranking (X2, X3). Rollout budget (X5). Dynamics (X6). Data rule (X7). Range of validity (X4) | Figures 1 to 4, Table 1 |
| 7 | Related work | 0.5 | Evaluation in world models; policy differences; decision-aware model learning; reward pseudometrics; data design for evaluation | `02_prior_work.md` |
| 8 | Limitations and conclusion | 0.5 | Local families, first-order theory, linear dynamics theory, simulated testbeds. Each stated once | |

## Appendix

- A. Proofs of every result in Sections 3 to 5, plus the mixture lemma
- B. Exact verification on tabular MDPs and the linear-Gaussian system (the existing toys)
- C. The pairwise contrast identity, its corollaries and the contrast diagnostics
- D. Context-limited world models: the k ≥ G + 2 threshold and expert-data inflation (X8)
- E. Deep linear dynamics and the reversal bound (X6 side experiment)
- F. Experimental details: zoo construction, estimators, compute
- G. Additional results: MMRV, top-1 regret, per-model tables, stretch testbeds

## Figures and tables

- **Figure 1.** Predicted against measured τ, one point per world model, all three tasks, with the arcsin curve. The headline result.
- **Figure 2.** Spearman correlation with τ for each world-model metric, with bootstrap intervals.
- **Figure 3.** (a) The lag between validation loss and τ, plotted against training step on a log axis for one task. (b) Misranking period against slow-direction data variance on log-log axes, with the predicted slope.
- **Figure 4.** τ by data-collection design on each task.
- **Table 1.** Per task: number of models, Pearson r between predicted and measured τ, calibration slope, mean gap.

## Objections to expect, and answers

1. *"The arcsin relation is classical, and EPIC already uses correlations."* The Gaussian identity is classical. The contribution is identifying which pair of vectors governs world-model ranking, the model gradient under the model's own occupancy, and showing that it predicts learned models' rankings. EPIC and STARC compare reward functions and give no rank-correlation law for dynamics models.
2. *"This only holds near a base policy."* Correct, and X4 measures how far it reaches, including real training-run checkpoints. Checkpoint selection late in a run is close to the local regime.
3. *"The alignment needs the true gradient, which needs real interaction."* X1 measures how few real directions suffice. The dynamics and data results also give decisions that never need ρ at test time.
4. *"The dynamics theory is linear."* X6 tests the predictions on MLP ensembles, and Appendix E checks deep linear networks.
5. *"MuJoCo is not a video world model."* It is the testbed where true gradients are cheap and exact, which the test requires. Video evaluators are the natural next step and are named as such.
6. *"arXiv 2611.01139 already bounds ranking error."* That paper bounds the error on a gap. This one gives the expected rank correlation exactly, plus dynamics and a data rule. Cite it in the introduction.
7. *"Gradient matching for model learning already exists (Abachi et al.)."* The law says why that objective is the right one for ranking, and H3 tests the part prior work leaves out, which is occupancy under the model.

## Writing notes

Follow the rules in `CLAUDE.md`. In particular, give an interpretation after every theorem and formula, reuse the named quantities (alignment ρ, gain κ, spread S) without renaming them, keep numbers out of experiment prose apart from the essentials, and end each experiment paragraph with one sentence that starts with "Thus" and states what it showed.
