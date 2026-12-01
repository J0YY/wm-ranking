# World models as policy evaluators: handoff package

When does a learned world model rank robot policies in the same order as the real world? This package holds everything the project has produced up to 26 November 2026: the theory, the toy experiments that check it, the prior-work map, and the plan for an ICML 2027 submission (abstract 14 January, paper 22 January, anywhere on earth).

## Where things stand

The central result is an exact law. For checkpoints near a base policy, the expected Kendall τ between model and true scores equals (2/π) arcsin ρ, where ρ is the alignment between the policy gradient computed inside the model and the true one. From it follow an exact condition for perfect local ranking, a theory of how rankings change while the model trains, and a rule for collecting the model's training data. All of these are proved or derived, and all match tabular or linear toys exactly. None has been tested on a neural world model yet. That test is the main job of the next eight weeks.

## Files

| Path | What it is |
|---|---|
| `docs/01_results.md` | Every result with statement, meaning, proof, evidence and limits, plus an evidence ledger and open questions |
| `docs/02_prior_work.md` | Prior work by theme and a novelty verdict for each result |
| `docs/03_icml_spec.md` | The experiment plan: hypotheses, testbeds, estimators, experiments X0 to X8, timeline, fallbacks, compute |
| `docs/04_paper_outline.md` | Title options, draft abstract, section plan, figures, expected reviewer objections |
| `CLAUDE.md` | Context and writing rules for an assistant (or a collaborator) picking this up |
| `code/` | The toy scripts, `run_all.sh` and `requirements.txt` |
| `logs/` | Output of every script. A fresh run on 26 November reproduced all of them exactly |

## Running the toys

```
cd code
pip install -r requirements.txt
./run_all.sh               # about 7 minutes; writes ../logs_rerun/
diff -r ../logs ../logs_rerun
```

| Script | Result | Runtime |
|---|---|---|
| `arcsin_law_toy.py` | R1, R2 | 15 s |
| `dynamics_toy.py` | R4 | 30 s |
| `design_toy.py` | R5, R6 | 3 s |
| `ranking_toy.py`, `ranking_toy2.py`, `ranking_toy3.py`, `ranking_seeds.py` | R3 | about 70 s together |
| `hidden_variable_toy.py` | R7 | under 1 s |
| `lam_toy.py` | dropped side result C | under 1 s |
| `manifold_seeds.py`, `manifold_cond.py` | dropped side result B | about 5 minutes together |

`arcsin_law_toy.py`, `ranking_toy2.py`, `ranking_toy3.py` and `ranking_seeds.py` import helpers from `ranking_toy.py`, and the `manifold_*` scripts import `manifold_toy.py`, so run them from inside `code/`.

## Live docs

Two Claude docs from 24 November still exist: the [write-up](https://claude.ai/artifact/RVxRLHuJaWzz2cJj43bZDY) and the [old spec](https://claude.ai/artifact/Wve7xWTmqh3SwjtrLorGCY). They cover only the contrast identity (R3 here) and the earlier 14-week video-model plan. This package supersedes both.

## Next three actions

1. Write full proofs of R1, R2, R4 and R5 for the appendix. The sketches are in `docs/01_results.md`.
2. Build the estimator check X0 on a linear-quadratic system with known gradients (spec Section 6).
3. Launch the three SAC runs that produce the checkpoints for the MuJoCo testbed (spec Section 4).
