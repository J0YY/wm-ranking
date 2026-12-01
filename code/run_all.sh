#!/usr/bin/env bash
# Re-run every toy and write fresh logs to ../logs_rerun/. Compare with ../logs/ to check nothing drifted.
# Needs Python 3.10+ with numpy and scipy (see requirements.txt). Total runtime is a few minutes on a laptop.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../logs_rerun
run() { echo "== $1"; python3 "$1" > "../logs_rerun/$2" 2>&1; }

# Result 3 (derivation A): contrast identity, corollaries, diagnostics
run ranking_toy.py   log_ranking_toy.txt
run ranking_toy2.py  log_ranking_toy2.txt
run ranking_toy3.py  log_ranking_toy3.txt
run ranking_seeds.py log_ranking_seeds.txt
# Results 1 and 2: arcsin law
run arcsin_law_toy.py log_arcsin_law.txt
# Result 4: training dynamics
run dynamics_toy.py log_dynamics.txt
# Results 5 and 6: data rule and mixture lemma
run design_toy.py log_design.txt
# Result 7 (derivation D): context-limited models
run hidden_variable_toy.py log_hidden_variable.txt
# Dropped side results (derivations B and C)
run lam_toy.py        log_lam_toy.txt
run manifold_seeds.py log_manifold_seeds.txt
run manifold_cond.py  log_manifold_cond.txt

echo "done; compare with: diff -r ../logs ../logs_rerun"
