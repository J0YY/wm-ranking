"""X0: estimator validation on a linear-quadratic system with exact gradients (spec Section 6).

Run from the project root:  .venv/bin/python -m wmrank.experiments.x0 [config]
Checks, in order:
  A  finite-difference step h on the real (deterministic) side, and linearity of J at the planned step eps
  B  the debiased cosine against the exact alignment, at the planned episode counts, for noisy models
  C  measured E[tau] on a 400-policy pool against the noise-corrected arcsin prediction,
     with independent model noise and with common random numbers (CRN) across policies
  D  how the alignment error grows when only M of the p subspace directions are estimated
"""
import json
import os
import sys
import time

import numpy as np
import torch

from wmrank.envs.lq import LQ, make_system
from wmrank.grads.estimators import subspace_fd, cosine, debiased_cosine
from wmrank.analysis.tau import kendall_subsets, arcsin_tau, attenuation, gap_noise_var, calibration

torch.set_num_threads(4)
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cfg_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, 'wmrank', 'configs', 'x0.json')
cfg = json.load(open(cfg_path))
rng = np.random.default_rng(cfg['seed'])
t_start = time.time()

# ------------------------------------------------------------------ system, base policy, subspace
sd = make_system(rng, cfg['n'], cfg['m'], cfg['radius'], cfg['H'], cfg['target_scale'])
n, m, H = cfg['n'], cfg['m'], cfg['H']
real = LQ(sd['A'], sd['B'], sd['Q'], sd['R'], sd['xstar'], 0.0, H)
X0 = rng.standard_normal((cfg['n_init'], n))
K0 = sd['K_lqr'] + cfg['base_offset'] * np.sqrt(np.mean(sd['K_lqr'] ** 2)) * rng.standard_normal((m, n))
# bias set to its optimum for the base gain, so the return is not dominated by a tracking offset
k_var = torch.zeros(m, dtype=torch.float64, requires_grad=True)
f_k = lambda k: real.expected_return(torch.cat([torch.as_tensor(K0.ravel()), k]), X0)
g_k = torch.autograd.grad(f_k(k_var), k_var)[0]
H_k = torch.autograd.functional.hessian(f_k, k_var.detach())
phi0 = np.concatenate([K0.ravel(), (-torch.linalg.solve(H_k, g_k)).numpy()])
D, p = real.D, cfg['p']
# subspace inside the feedback-gain block (the analogue of a final-layer weight subspace)
P = np.zeros((D, p))
P[:m * n] = np.linalg.qr(rng.standard_normal((m * n, p)))[0]

J0 = real.expected_return(phi0, X0).item()
g = P.T @ real.grad(phi0, X0)
Z_lin = rng.standard_normal((200, p))


def nonlin_ratio(e):
    """sd of the part of J that the linear term misses, over sd of J, across 200 random family members"""
    Jz = real.expected_return(phi0[None] + e * Z_lin @ P.T, X0).numpy()
    return np.std(Jz - J0 - e * Z_lin @ g) / np.std(Jz), np.std(Jz)


def eps_for(target):
    lo, hi = 1e-6, 1.0
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if nonlin_ratio(mid)[0] < target else (lo, mid)
    return np.sqrt(lo * hi)


eps = eps_for(cfg['nonlin_target'])
print(f"system n={n} m={m} H={H}; base J0={J0:.2f}; |P'g|={np.linalg.norm(g):.3f}; closed-loop radius "
      f"{np.max(np.abs(np.linalg.eigvals(sd['A'] + sd['B'] @ K0))):.3f}")
print(f"eps={eps:.4g} chosen so the non-linear part is {cfg['nonlin_target']:.0%} of the score sd; "
      f"true-score sd across the family is then {nonlin_ratio(eps)[1] / abs(J0):.2%} of |J0|")

# ------------------------------------------------------------------ A. FD step and linearity
print("\nA  real side: relative error of the antithetic subspace estimate against the exact gradient")
score_real = lambda phis: real.expected_return(phis, X0).numpy()
for hf in cfg['h_fracs']:
    fd = subspace_fd(score_real, phi0, P, hf * eps)
    print(f"   h = {hf:<6} x eps: rel. error {np.linalg.norm(fd - g) / np.linalg.norm(g):.2e}, cosine {cosine(fd, g):.6f}")
h = cfg['h_frac'] * eps


# ------------------------------------------------------------------ zoo of models
def make_model(rng, sigma_w):
    a, b, c, d = rng.uniform(0, .08), rng.uniform(0, 1.0), rng.uniform(0, .8), rng.uniform(0, 1.0)
    Ah = sd['A'] + a * rng.standard_normal((n, n)) / np.sqrt(n)
    Bh = sd['B'] * (1 + b * rng.standard_normal((n, m))) + c * rng.standard_normal((n, m)) / np.sqrt(n)
    xh = sd['xstar'] + d * rng.standard_normal(n) / np.sqrt(n)
    return LQ(Ah, Bh, sd['Q'], sd['R'], xh, sigma_w, H)


zoo = []
while len(zoo) < cfg['n_models']:
    sw = cfg['sigma_w_levels'][len(zoo) % len(cfg['sigma_w_levels'])]
    mod = make_model(rng, sw)
    K, _ = mod.unpack(torch.as_tensor(phi0))
    if np.max(np.abs(np.linalg.eigvals((mod.A + mod.B @ K).numpy()))) > 0.98:
        continue
    gh = P.T @ mod.grad(phi0, X0)
    zoo.append(dict(model=mod, sw=sw, gh=gh, rho=cosine(g, gh)))
rhos = np.array([z['rho'] for z in zoo])
print(f"\nzoo: {len(zoo)} models, sigma_w in {cfg['sigma_w_levels']}, exact rho from {rhos.min():.2f} to {rhos.max():.2f} "
      f"(quartiles {np.percentile(rhos, 25):.2f}, {np.median(rhos):.2f}, {np.percentile(rhos, 75):.2f})")


# ------------------------------------------------------------------ B. debiased cosine
def model_fd(mod, seed, n_rep=1, crn=True):
    return subspace_fd(lambda phis: mod.sample_return(phis, X0, seed, crn=crn, n_rep=n_rep), phi0, P, h)


print(f"\nB  alignment estimate with CRN finite differences, {cfg['n_init']} initial states, "
      f"{cfg['est_reps']} independent estimates per model")
est = {}
for n_rep in cfg['n_rep_levels']:
    rows = []
    for i, z in enumerate(zoo):
        db, nv, gh_err = [], [], []
        for r in range(cfg['est_reps']):
            sa, sb = 10_000 * (i + 1) + 2 * r, 10_000 * (i + 1) + 2 * r + 1
            gha, ghb = model_fd(z['model'], sa, n_rep), model_fd(z['model'], sb, n_rep)
            db.append(debiased_cosine(g, g, gha, ghb))
            nv.append(cosine(g, 0.5 * (gha + ghb)))
            gh_err.append(np.linalg.norm(gha - z['gh']) / np.linalg.norm(z['gh']))
        rows.append((z['rho'], np.nanmean(db), np.nanstd(db), np.mean(np.isnan(db)), np.mean(nv), np.mean(gh_err), db[0]))
    R = np.array(rows)
    est[n_rep] = R
    print(f"   {n_rep} rollout(s) per initial state ({2 * p * cfg['n_init'] * n_rep} model rollouts per half):")
    for sw in cfg['sigma_w_levels']:
        sel = np.array([z['sw'] == sw for z in zoo])
        Rs = R[sel]
        print(f"     sigma_w={sw:<5} rel. error of one half's gradient {Rs[:, 5].mean():.3f};"
              f" debiased bias {np.mean(Rs[:, 1] - Rs[:, 0]):+.4f}, sd {Rs[:, 2].mean():.4f}, "
              f"max |bias| {np.max(np.abs(Rs[:, 1] - Rs[:, 0])):.4f}, failed {Rs[:, 3].mean():.0%};"
              f" naive bias {np.mean(Rs[:, 4] - Rs[:, 0]):+.4f}")
    err1 = np.abs(R[:, 6] - R[:, 0])
    print(f"     single-estimate |error| over all models: mean {np.nanmean(err1):.4f}, 90th pct {np.nanpercentile(err1, 90):.4f}, "
          f"max {np.nanmax(err1):.4f}")

zn = max((z for z in zoo if z['sw'] == max(cfg['sigma_w_levels'])), key=lambda z: z['rho'])
fa = model_fd(zn['model'], 1, crn=False)
print(f"   without CRN (fresh noise for every evaluation), sigma_w={zn['sw']}: rel. error of one gradient "
      f"{np.linalg.norm(fa - zn['gh']) / np.linalg.norm(zn['gh']):.1f}")

# ------------------------------------------------------------------ C. tau pool and the noise correction
print(f"\nC  pool of {cfg['pool']} policies, E[tau] over {cfg['n_subsets']} subsets of {cfg['subset_k']}")
Zp = rng.standard_normal((cfg['pool'], p))
phis = phi0[None] + eps * Zp @ P.T
true = real.expected_return(phis, X0).numpy()
pairs = rng.choice(cfg['pool'], size=(cfg['noise_pairs'], 2), replace=True)
res = {k: [] for k in ('exact', 'crn', 'indep')}
for i, z in enumerate(zoo):
    mod = z['model']
    rho_hat = est[1][i, 6]
    exact_scores = mod.expected_return(phis, X0).numpy()
    t_ex = kendall_subsets(true, exact_scores, cfg['subset_k'], cfg['n_subsets'], rng).mean()
    res['exact'].append((z['rho'], arcsin_tau(z['rho']), t_ex))
    if z['sw'] == 0:
        continue
    for crn, key in ((True, 'crn'), (False, 'indep')):
        taus, vobs = [], []
        for sset in range(cfg['pool_seed_sets']):
            sc = mod.sample_return(phis, X0, 777 + 31 * i + sset, crn=crn)
            taus.append(kendall_subsets(true, sc, cfg['subset_k'], cfg['n_subsets'], rng).mean())
            vobs.append(np.var(sc))
        gaps = np.zeros((cfg['noise_pairs'], cfg['noise_reps']))
        for r in range(cfg['noise_reps']):
            sc2 = mod.sample_return(phis[pairs.ravel()], X0, 5_000_000 + 1000 * i + r, crn=crn).reshape(-1, 2)
            gaps[:, r] = sc2[:, 0] - sc2[:, 1]
        sig2 = gap_noise_var(gaps)
        att = attenuation(np.mean(vobs), sig2)
        res[key].append((z['rho'], arcsin_tau(rho_hat * att), np.mean(taus), att, arcsin_tau(z['rho']), arcsin_tau(z['rho'] * att)))
for key, label in (('exact', 'exact model scores (no rollout noise)'), ('indep', 'sampled scores, independent noise'),
                   ('crn', 'sampled scores, CRN across policies')):
    Rk = np.array(res[key])
    c = calibration(Rk[:, 1], Rk[:, 2])
    line = f"   {label:40s} {len(Rk):2d} models: r={c['r']:.3f} slope={c['slope']:.2f} intercept={c['intercept']:+.3f} mean gap={c['gap']:.3f}"
    if key != 'exact':
        c0 = calibration(Rk[:, 4], Rk[:, 2])
        ce = calibration(Rk[:, 5], Rk[:, 2])
        line += (f"; attenuation from {Rk[:, 3].min():.2f} to {Rk[:, 3].max():.2f}; without the correction gap={c0['gap']:.3f}, "
                 f"with exact rho and the correction gap={ce['gap']:.3f}")
    print(line)
np.save(os.path.join(root, 'logs', 'x0_pool_rows.npy'), np.array(res['crn']))

# ------------------------------------------------------------------ E. step size and curvature (noise-free)
print("\nE  larger steps, exact model scores: measured E[tau] against arcsin(exact rho)")
for target in cfg['nonlin_sweep']:
    e = eps_for(target)
    ph = phi0[None] + e * Zp @ P.T
    tr = real.expected_return(ph, X0).numpy()
    rows = []
    for z in zoo:
        sc = z['model'].expected_return(ph, X0).numpy()
        if not np.all(np.isfinite(sc)):
            continue
        rows.append((arcsin_tau(z['rho']), kendall_subsets(tr, sc, cfg['subset_k'], cfg['n_subsets'], rng).mean()))
    rows = np.array(rows)
    c = calibration(rows[:, 0], rows[:, 1])
    print(f"   non-linear share {target:<4} (eps={e:.3g}, score sd {nonlin_ratio(e)[1] / abs(J0):.2%} of |J0|): "
          f"{len(rows)} models, r={c['r']:.3f} slope={c['slope']:.2f} mean gap={c['gap']:.3f}, "
          f"mean measured minus predicted {np.mean(rows[:, 1] - rows[:, 0]):+.3f}")

# ------------------------------------------------------------------ D. fewer directions
print("\nD  alignment from only M of the p directions (exact gradients, 200 random subsets of directions per model)")
for M in cfg['M_levels']:
    errs = []
    for z in zoo:
        for _ in range(200):
            j = rng.choice(p, M, replace=False)
            errs.append(cosine(g[j], z['gh'][j]) - z['rho'])
    errs = np.abs(errs)
    print(f"   M={M:2d}: mean |rho_M - rho| {errs.mean():.3f}, 90th pct {np.percentile(errs, 90):.3f}")

print(f"\nruntime {time.time() - t_start:.0f} s")
