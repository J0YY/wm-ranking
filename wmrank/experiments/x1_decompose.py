"""X1 pilot analysis: predictors of measured tau (including the finite-eps one), a linear / non-linear split of the score correlation, and X2
Spearman comparisons with a bootstrap over models resampled by data source (spec Section 7).

Reads runs/x1/<task>/pool.npz, the results file and the saved model pool scores, so it needs a run with
"save_scores": true.

.venv/bin/python -m wmrank.experiments.x1_decompose runs/x1/HalfCheetah-v5 results_clamp.jsonl
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

d, name = sys.argv[1], sys.argv[2]
R = [json.loads(l) for l in open(os.path.join(d, name))]
b = np.load(os.path.join(d, 'pool.npz'))
Z, true = b['Z'], b['true']
X = np.c_[np.ones(len(Z)), Z]
A = lambda x: 2 / np.pi * np.arcsin(np.clip(x, -1, 1))


def split(y):
    """Least-squares linear part of y in the family coordinates (centred) and the residual."""
    f = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return f - f.mean(), y - f


lt, nt = split(true)
print(f"{os.path.basename(d)}: {len(R)} models, pool {len(true)}; true linear share on the pool {lt.var() / true.var():.3f} "
      f"(in-sample, {X.shape[1]} parameters)")
print(f"{'model':36s} {'share':>5s} {'r_lin':>6s} {'r_nl':>6s} {'corr':>6s} {'tau':>6s} {'A(corr)':>7s} {'A(fin)':>6s} "
      f"{'A(rho_eff)':>10s} {'A(cos)':>6s}")
rows = []
for r in R:
    pm = np.load(os.path.join(d, 'scores', r['model'] + '.npz'))['pools']
    lm, nm = split(pm.mean(0))
    rl, rn = np.corrcoef(lt, lm)[0, 1], np.corrcoef(nt, nm)[0, 1]
    c = np.mean([np.corrcoef(true, q)[0, 1] for q in pm])
    rows.append(dict(data=r['data'], share=lm.var() / pm.mean(0).var(), r_lin=rl, r_nl=rn, corr=c, tau=r['tau'],
                     rho_eff=r['rho_eff'], cos=r['rho_hat'], fin=r['fin_corr'], onestep=-r['onestep_mse'], value=-r['value_err']))
    print(f"{r['model']:36s} {rows[-1]['share']:5.2f} {rl:+6.3f} {rn:+6.3f} {c:+6.3f} {r['tau']:+6.3f} {A(c):+7.3f} {A(r['fin_corr']):+6.3f} "
          f"{A(r['rho_eff']):+10.3f} {A(r['rho_hat']):+6.3f}")
col = lambda k: np.array([x[k] for x in rows])
tau = col('tau')
print(f"\ncorrelation of r_lin and r_nl across models {np.corrcoef(col('r_lin'), col('r_nl'))[0, 1]:.2f}")
print("\npredicted against measured tau")
print(f"   (finite-eps and pool correlations agree across models at r={np.corrcoef(col('fin'), col('corr'))[0, 1]:.3f}, "
      f"mean |difference| {np.mean(np.abs(col('fin') - col('corr'))):.3f})")
for k, lab in (('corr', 'arcsin of the pool score correlation'), ('fin', 'arcsin finite-eps (gradient sample)'),
               ('rho_eff', 'arcsin rho_eff (linear parts)'),
               ('cos', 'arcsin of the gradient cosine')):
    p = A(col(k))
    s, i = np.polyfit(p, tau, 1)
    print(f"   {lab:38s} r={np.corrcoef(p, tau)[0, 1]:.3f} slope={s:.2f} intercept={i:+.3f} mean gap={np.mean(np.abs(p - tau)):.3f}")

rng = np.random.default_rng(0)
groups = sorted(set(col('data')))
gidx = {g: np.where(col('data') == g)[0] for g in groups}
metrics = ('fin', 'cos', 'rho_eff', 'value', 'onestep')
boot = {k: [] for k in metrics}
for _ in range(2000):
    idx = np.concatenate([gidx[g] for g in rng.choice(groups, len(groups))])
    if len(set(tau[idx])) < 3:
        continue
    for k in metrics:
        boot[k].append(spearmanr(col(k)[idx], tau[idx])[0])
print(f"\nSpearman with tau ({len(groups)} data sources resampled as groups, 2000 resamples; error metrics negated)")
for k in metrics:
    lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
    print(f"   {k:8s} {spearmanr(col(k), tau)[0]:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
for k in ('fin', 'cos'):
    diff = np.array(boot[k]) - np.array(boot['value'])
    print(f"   {k} minus value error: {spearmanr(col(k), tau)[0] - spearmanr(col('value'), tau)[0]:+.3f}  "
          f"[{np.nanpercentile(diff, 2.5):+.3f}, {np.nanpercentile(diff, 97.5):+.3f}]")

# Out-of-sample calibration. The pool correlation is computed on the same policies as measured tau, so its match
# tests the arcsin form only. The finite-eps predictor uses an independent sample of the family (the true gradient
# sample, shared by all models), so its errors include the sampling error of both samples, common to every model.
# Two references: a bootstrap over the true gradient directions, and predicting one half of the pool from the other.
from scipy.stats import kendalltau

sg = np.load(os.path.join(d, 'base.npz'))['sg']
Mg = len(sg) // 2
FS = [np.load(os.path.join(d, 'scores', r['model'] + '.npz'))['fin_scores'] for r in R]
PS = [np.load(os.path.join(d, 'scores', r['model'] + '.npz'))['pools'] for r in R]
S = []
for _ in range(1000):
    i = rng.integers(0, Mg, Mg)
    ii = np.concatenate([i, i + Mg])
    p = np.array([A(np.mean([np.corrcoef(sg[ii], q[ii])[0, 1] for q in fs])) for fs in FS])
    S.append(np.polyfit(p, tau, 1)[0])
print(f"\nout-of-sample calibration")
print(f"   finite-eps slope, bootstrap over the {Mg} true directions: [{np.percentile(S, 2.5):.2f}, {np.percentile(S, 97.5):.2f}]")
S, G = [], []
for _ in range(300):
    perm = rng.permutation(len(true))
    a, b_ = perm[:len(true) // 2], perm[len(true) // 2:]
    pred = np.array([A(np.mean([np.corrcoef(true[a], q[a])[0, 1] for q in ps])) for ps in PS])
    meas = np.array([np.mean([kendalltau(true[b_], q[b_])[0] for q in ps]) for ps in PS])
    S.append(np.polyfit(pred, meas, 1)[0])
    G.append(np.mean(np.abs(pred - meas)))
print(f"   pool halves, arcsin of Pearson on one against Kendall on the other (300 splits): slope median "
      f"{np.median(S):.2f} [{np.percentile(S, 2.5):.2f}, {np.percentile(S, 97.5):.2f}], mean gap median {np.median(G):.3f} "
      f"[{np.percentile(G, 2.5):.3f}, {np.percentile(G, 97.5):.3f}]")
