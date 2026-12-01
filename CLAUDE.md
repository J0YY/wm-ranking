# Context for continuing this project

Owner: Joy. Research on when learned world models rank robot policies correctly, aimed at ICML 2027 (abstract 14 January 2027, full paper 22 January 2027, anywhere on earth). Read `README.md` first, then `docs/01_results.md`.

## State of the work

- The main result is the arcsin law (R1): near a base policy, E[τ] = (2/π) arcsin ρ, where ρ is the Σ-cosine between the model's policy gradient (under the model's own occupancy and advantages) and the true policy gradient.
- R2 to R7 follow from it or sit beside it. Each is proved or derived, and each is checked exactly in a tabular or linear toy. The evidence ledger in `docs/01_results.md` says which.
- X0 passed on 29 November. A 16-model X1 pilot on HalfCheetah ran the same day and was rerun on 30 November after a MuJoCo reset fix, with the finite-ε predictor added (see `docs/01_results.md`). `docs/03_icml_spec.md` is the plan for the rest.
- The toy logs in `logs/` reproduce exactly from `code/run_all.sh`.

## How to work on it

- Report results honestly, including nulls and failed replications. The project has already corrected several overclaims (listed in `docs/01_results.md`), and the same standard applies going forward.
- Treat novelty claims conservatively. The arcsin identity, Laguerre's rule and A-optimal design are classical tools. The new parts are named in `docs/02_prior_work.md`, and nothing beyond them should be claimed without a search.
- Keep the evidence ledger current whenever a result is added, tested or dropped.
- Prefer surgical edits to existing files over full rewrites.
- New experiment code goes in the `wmrank/` layout from spec Section 11. Leave the toy scripts unchanged so their logs stay reproducible.

## Writing rules

These apply to everything written for the project: docs, the paper, messages.

Always:
- Use no em dashes. Use commas, full stops or parentheses.
- Avoid the "not X but Y" construction.
- Vary sentence length.
- Give a plain-words interpretation right after each theorem, formula or table.
- Use noun-phrase run-in heads such as "Meaning." or "Evidence.".
- In experiment prose, keep numbers to the essential few and close each experiment with one sentence that starts with "Thus".
- State each limitation once, in one place.
- Name a quantity once and keep using that name (alignment ρ, gain κ, spread S).

Avoid:
- closers of the form "This is X, not Y"
- pre-registration ritual
- more precision than the claim needs
- internal vocabulary such as cells, arms or gates in paper prose
- one-line verdicts
- sentences that announce what comes next
- setting up a claim only to deny it
- piles of caveats
- frequent "whereas"
- repeated lists of three
- neat summary endings
- repeated "therefore"
- sentences that build up to a colon
- "What X is, is Y"
- intensifiers
- abstract ideas acting as agents
- trailing "-ing" clauses
- heavy semicolons
- vague hedges

## Key dates

| Date | Event |
|---|---|
| 3 Dec 2026 | Decision point 0: estimators validated (X0) |
| 10 Dec 2026 | Decision point 1: arcsin law pilot on HalfCheetah (X1) |
| 24 Dec 2026 | Decision point 2: X1, X2, X5 on all three tasks |
| 7 Jan 2027 | Decision point 3: experiments freeze |
| 14 Jan 2027 | ICML abstract deadline |
| 22 Jan 2027 | ICML full paper deadline |

Recheck the ICML dates against the official call.
