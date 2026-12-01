"""X4 (T0 part): why the arcsin law held up to eps = 0.5 in the tabular toy (open question 1 in 01_results.md).

Splits the change in J along a checkpoint family into three parts:
  linear     eps <u, g>                                    (what the first-order law uses)
  PDL term   L(theta) = sum_s d^mu(s) sum_a (pi_theta - mu)(a|s) Q^mu(s,a) / (1 - gamma)
             first order in the policy and exact in theta, so it carries the curvature of the softmax map
  rest       J - J0 - L, which comes from the occupancy shift (curvature of J as a function of pi)
The model's scores are split the same way with its own d_hat, Q_hat. Reuses the toy's MDP, base policy and models
without modifying the toy.

Run from code/:  ../.venv/bin/python ../wmrank/experiments/x4_tabular_curvature.py
"""
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
with contextlib.redirect_stdout(io.StringIO()):
    import arcsin_law_toy as T            # executes the toy silently and exposes its objects
from ranking_toy import occupancy, policy_eval

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from wmrank.analysis.tau import kendall_subsets, arcsin_tau

rng = np.random.default_rng(12)
S, A, gamma = T.S, T.A, T.gamma
mu, P, r, rho0 = T.mu, T.P, T.r, T.rho0
models = T.models[:30]


def pdl_weights(P_, r_):
    d = occupancy(P_, mu, rho0)
    _, Q = policy_eval(P_, r_, mu)
    return d[:, None] * Q / (1 - gamma)


Wt, J0 = pdl_weights(P, r), T.J(P, r, mu, rho0)
side = [(pdl_weights(Ph, rh), T.J(Ph, rh, mu, rho0), T.grad(Ph, rh, mu, rho0)) for Ph, rh in models]
print(f"{len(models)} models from the toy; pool of 200 checkpoints per step size; E[tau] over 300 subsets of 12\n")
print(" eps   score sd   not linear   not in PDL   |tau - arcsin rho|   |tau - arcsin corr(L, L_hat)|")
for eps in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0):
    U = rng.standard_normal((200, S, A))
    pis = np.array([T.tilt(mu, eps * u) for u in U])
    Jt = np.array([T.J(P, r, pi, rho0) for pi in pis]) - J0
    Lt = np.einsum('ksa,sa->k', pis - mu, Wt)
    lin = eps * np.einsum('ksa,sa->k', U, T.g)
    g1, g2 = [], []
    for (Ph, rh), (Wh, J0h, gh) in zip(models, side):
        Jh = np.array([T.J(Ph, rh, pi, rho0) for pi in pis]) - J0h
        Lh = np.einsum('ksa,sa->k', pis - mu, Wh)
        rho = np.sum(T.g * gh) / np.linalg.norm(T.g) / np.linalg.norm(gh)
        tau = kendall_subsets(Jt, Jh, 12, 300, rng).mean()
        g1.append(abs(tau - arcsin_tau(rho)))
        g2.append(abs(tau - arcsin_tau(np.corrcoef(Lt, Lh)[0, 1])))
    print(f" {eps:<4}  {np.std(Jt) / abs(J0):7.2%}   {np.std(Jt - lin) / np.std(Jt):9.3f}   "
          f"{np.std(Jt - Lt) / np.std(Jt):9.3f}   {np.mean(g1):17.3f}   {np.mean(g2):24.3f}")
print("\nthe gap at eps = 0.05, where J is close to linear, is the sampling floor of this pool size")
