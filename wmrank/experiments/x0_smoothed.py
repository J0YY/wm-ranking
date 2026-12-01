"""X0, second part: the smoothed-gradient estimator for returns that are rough in the policy parameters.

The MuJoCo returns are rough at small parameter scales (finite differences at nearby h disagree), so point
gradients are unusable there. This script validates the replacement on the LQ system, where the smooth part is
exact. A deterministic rough term a * sum_j sin(w <r_j, phi> + c_j) is added to the true score (and an independent
one, at a different amplitude, to each model score). Rollout noise in the model is sampled with CRN as in X0.
For each model the prediction is arcsin(rho_eff) with
    rho_eff = eps^2 <g_eps, g_hat_eps> / (sd J * sd J_hat),
using smoothed gradients from independent antithetic samples, and it is compared with measured E[tau] on a
400-policy pool. The variances are estimated from the gradient samples, not from the pool.

.venv/bin/python -u -m wmrank.experiments.x0_smoothed [stein|regression] [M]
(no arguments reproduces logs/log_x0_smoothed.txt)
"""
import json
import os
import time

import numpy as np
import torch

from wmrank.envs.lq import LQ, make_system
from wmrank.grads.estimators import smoothed_grad_halves, regression_grad_halves, effective_alignment, cosine
from wmrank.analysis.tau import kendall_subsets, arcsin_tau, calibration

torch.set_num_threads(2)
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cfg = json.load(open(os.path.join(root, 'wmrank', 'configs', 'x0.json')))
rng = np.random.default_rng(1)
t0 = time.time()
n, m, H, p = cfg['n'], cfg['m'], cfg['H'], cfg['p']
sd = make_system(rng, n, m, cfg['radius'], H, cfg['target_scale'])
real = LQ(sd['A'], sd['B'], sd['Q'], sd['R'], sd['xstar'], 0.0, H)
X0 = rng.standard_normal((cfg['n_init'], n))
K0 = sd['K_lqr'] + cfg['base_offset'] * np.sqrt(np.mean(sd['K_lqr'] ** 2)) * rng.standard_normal((m, n))
k_var = torch.zeros(m, dtype=torch.float64, requires_grad=True)
f_k = lambda k: real.expected_return(torch.cat([torch.as_tensor(K0.ravel()), k]), X0)
g_k = torch.autograd.grad(f_k(k_var), k_var)[0]
phi0 = np.concatenate([K0.ravel(), (-torch.linalg.solve(torch.autograd.functional.hessian(f_k, k_var.detach()), g_k)).numpy()])
P = np.zeros((real.D, p))
P[:m * n] = np.linalg.qr(rng.standard_normal((m * n, p)))[0]
g = P.T @ real.grad(phi0, X0)
Zl = rng.standard_normal((200, p))
J0 = real.expected_return(phi0, X0).item()


def nonlin(e):
    Jz = real.expected_return(phi0[None] + e * Zl @ P.T, X0).numpy()
    return np.std(Jz - J0 - e * Zl @ g) / np.std(Jz)


lo, hi = 1e-6, 1.0
for _ in range(40):
    mid = np.sqrt(lo * hi)
    lo, hi = (mid, hi) if nonlin(mid) < cfg['nonlin_target'] else (lo, mid)
eps = np.sqrt(lo * hi)
lin_sd = eps * np.linalg.norm(g)


def rough(amp, seed, K=64):
    """Deterministic rough function of the family coordinate z = P^T (phi - phi0) / eps, with sd amp times the sd
    of the linear part of J. Its correlation length in z is about 0.3, far below the family's unit scale, so it
    is nearly independent across family members and its smoothed gradient at scale eps is close to zero."""
    r = np.random.default_rng(seed)
    Rz = r.standard_normal((K, p)) * (20 / np.sqrt(p))
    c = r.uniform(0, 2 * np.pi, K)
    return lambda phis: amp * lin_sd * np.sqrt(2 / K) * np.sin(((np.asarray(phis) - phi0) @ P / eps) @ Rz.T + c).sum(1)


def make_model(r, sigma_w):
    a, b, c, d = r.uniform(0, .08), r.uniform(0, 1.0), r.uniform(0, .8), r.uniform(0, 1.0)
    Ah = sd['A'] + a * r.standard_normal((n, n)) / np.sqrt(n)
    Bh = sd['B'] * (1 + b * r.standard_normal((n, m))) + c * r.standard_normal((n, m)) / np.sqrt(n)
    xh = sd['xstar'] + d * r.standard_normal(n) / np.sqrt(n)
    return LQ(Ah, Bh, sd['Q'], sd['R'], xh, sigma_w, H)


Zp = rng.standard_normal((cfg['pool'], p))
phis = phi0[None] + eps * Zp @ P.T
import sys
M = int(sys.argv[2]) if len(sys.argv) > 2 else 64
EST = sys.argv[1] if len(sys.argv) > 1 else 'stein'
grad_halves = {'stein': smoothed_grad_halves, 'regression': regression_grad_halves}[EST]
tag = '' if EST == 'stein' else EST + ' '
print(f"eps={eps:.4g}; {tag}smoothed gradients from {M} antithetic pairs per side ({2 * M} evaluations), split in halves")
for amp_true in (0.0, 0.5, 1.0):
    rt = rough(amp_true, 7)
    true_fn = lambda ph: real.expected_return(ph, X0).numpy() + rt(ph)
    true_pool = true_fn(phis)
    ga, gb, st = grad_halves(true_fn, phi0, P, eps, M, rng)
    rows = []
    for i in range(24):
        sw = (0.03, 0.1, 0.3)[i % 3]
        amp_m = (0.0, 0.5)[(i // 3) % 2]
        mod = make_model(rng, sw)
        K, _ = mod.unpack(torch.as_tensor(phi0))
        if np.max(np.abs(np.linalg.eigvals((mod.A + mod.B @ K).numpy()))) > 0.98:
            continue
        rm = rough(amp_m, 100 + i)
        seed = 9000 + 10 * i
        model_fn = lambda ph, s=seed: mod.sample_return(ph, X0, s, crn=True) + rm(ph)
        gha, ghb, sm = grad_halves(lambda ph: model_fn(ph, seed + 1), phi0, P, eps, M, rng)
        rho_eff = effective_alignment(ga, gb, gha, ghb, eps, np.var(st), np.var(sm))
        tau = kendall_subsets(true_pool, model_fn(phis, seed + 2), cfg['subset_k'], cfg['n_subsets'], rng).mean()
        rho_exact = cosine(g, P.T @ mod.grad(phi0, X0))
        rows.append((arcsin_tau(rho_eff), tau, arcsin_tau(rho_exact)))
    R = np.array(rows)
    c = calibration(R[:, 0], R[:, 1])
    c0 = calibration(R[:, 2], R[:, 1])
    print(f"   rough amplitude on the true side {amp_true}: {len(R)} models, r={c['r']:.3f} slope={c['slope']:.2f} "
          f"intercept={c['intercept']:+.3f} mean gap={c['gap']:.3f}; arcsin of the exact smooth rho instead: mean gap={c0['gap']:.3f}")
print(f"runtime {time.time() - t0:.0f} s")
