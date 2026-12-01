"""X1: the arcsin law on neural world models (spec Section 6). Also records the X2 baselines for each model.

.venv/bin/python -u -m wmrank.experiments.x1 wmrank/configs/x1_halfcheetah.json
Stages are cached under runs/x1/<task>/ so the script can be stopped and restarted:
  base.npz      J0, the step eps, the true gradient halves (subspace coordinates), and the gradient sample itself
                (Zg, sg), which the finite-eps predictor reuses
  pool.npz      the pool of perturbed policies and their true scores
  data_*.npz    world-model training data for each data source
  model_*.pt    trained ensembles (one file per training run, holding its snapshots)
  results.jsonl one line per evaluated model
"""
import json
import os
import sys
import time

import numpy as np
import torch

from wmrank.envs.mujoco_tasks import Task
from wmrank.policies.perturb import FinalLayerFamily
from wmrank.models.ensemble import Ensemble, train, model_returns
from wmrank.models.data import collect, uniform_behaviour, family_behaviour
from wmrank.grads.estimators import cosine, debiased_cosine, smoothed_grad_halves, regression_grad_halves, effective_alignment
from wmrank.analysis.tau import kendall_subsets, arcsin_tau, attenuation, gap_noise_var, calibration

cfg = json.load(open(sys.argv[1]))
torch.set_num_threads(cfg.get('threads', 4))
out = os.path.join('runs', 'x1', cfg['task'] + cfg.get('tag', ''))
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(cfg['seed'])
T0 = time.time()
log_f = open(os.path.join(out, 'log.txt'), 'a')


def log(s):
    print(s, flush=True)
    log_f.write(s + '\n')
    log_f.flush()


task = Task(cfg['task'], cfg['n_init'], cfg['H'])
fam = FinalLayerFamily(cfg['base_ckpt'], cfg['p'], cfg['basis_seed'])
P, phi0 = fam.P, fam.phi0
init_obs = np.zeros((cfg['n_init'], task.obs_dim))
for j, (qp, qv) in enumerate(task.init):
    e = task.envs(1)[0]
    e.set_state(qp, qv)
    init_obs[j] = e._get_obs()
grad_halves = {'stein': smoothed_grad_halves, 'regression': regression_grad_halves}[cfg.get('grad_est', 'stein')]
true_score = lambda phis: task.returns(fam.sim_act_fn(np.asarray(phis)), len(phis))
log(f"== X1 {cfg['task']} base {cfg['base_ckpt']} D={fam.D} p={cfg['p']} ({time.ctime()})")

# ------------------------------------------------------------------ stage 1: eps and the smoothed true gradient
# MuJoCo returns are rough at small parameter scales, so the gradient is the Gaussian-smoothed one at the family's
# own scale eps. eps is the grid value where the linear part explains the largest share of the score variance.
fb = os.path.join(out, 'base.npz')
M_scan = cfg.get('M_scan', cfg['M_true'])
if os.path.exists(fb):
    b = np.load(fb)
    J0, eps, ga, gb, var_true = float(b['J0']), float(b['eps']), b['ga'], b['gb'], float(b['var_true'])
    Zg, sg = (b['Zg'], b['sg']) if 'Zg' in b.files else (None, None)
else:
    J0 = float(true_score(phi0[None])[0])
    log(f"   J0={J0:.2f}; scanning eps with {M_scan} antithetic pairs ({cfg.get('grad_est', 'stein')})")
    best = None
    for e in cfg['eps_grid']:
        Z_ = rng.standard_normal((M_scan, cfg['p']))
        ga_, gb_, s_ = grad_halves(true_score, phi0, P, e, M_scan, rng, Z=Z_)
        share = e ** 2 * (ga_ @ gb_) / np.var(s_)
        log(f"   eps={e:g}: score sd {np.std(s_):.2f} ({np.std(s_) / abs(J0):.2%} of |J0|), linear share {share:.3f}, "
            f"cosine of the two halves {cosine(ga_, gb_):.3f}  [{time.time() - T0:.0f}s]")
        if best is None or share > best[0]:
            best = (share, e, ga_, gb_, np.var(s_), Z_, s_)
    _, eps, ga, gb, var_true, Zg, sg = best
    if M_scan != cfg['M_true']:
        Zg = rng.standard_normal((cfg['M_true'], cfg['p']))
        ga, gb, sg = grad_halves(true_score, phi0, P, eps, cfg['M_true'], rng, Z=Zg)
        var_true = np.var(sg)
        log(f"   eps={eps:g} again with {cfg['M_true']} pairs: linear share {eps ** 2 * (ga @ gb) / var_true:.3f}, "
            f"cosine of the two halves {cosine(ga, gb):.3f}")
    np.savez(fb, J0=J0, eps=eps, ga=ga, gb=gb, var_true=var_true, Zg=Zg, sg=sg)
if Zg is None:
    # base.npz from before the sample was kept: replay the stage-1 draws of the seeded generator, re-evaluate the
    # true scores at the recovered sample, and accept it only if the fit reproduces the stored gradient halves.
    r_ = np.random.default_rng(cfg['seed'])
    Zs = [r_.standard_normal((M_scan, cfg['p'])) for _ in cfg['eps_grid']]
    Zg = r_.standard_normal((cfg['M_true'], cfg['p'])) if M_scan != cfg['M_true'] else Zs[cfg['eps_grid'].index(eps)]
    log(f"   recovering the gradient sample ({2 * len(Zg)} true evaluations)")
    ga_, gb_, sg = grad_halves(true_score, phi0, P, eps, len(Zg), None, Z=Zg)
    assert np.allclose(ga_, ga) and np.allclose(gb_, gb) and np.isclose(np.var(sg), var_true), 'replay does not match'
    np.savez(fb, J0=J0, eps=eps, ga=ga, gb=gb, var_true=var_true, Zg=Zg, sg=sg)
    log(f"   recovered; the fit reproduces the stored halves  [{time.time() - T0:.0f}s]")
phis_g = np.concatenate([phi0[None] + eps * Zg @ P.T, phi0[None] - eps * Zg @ P.T])   # the order grad_halves uses
g = 0.5 * (ga + gb)
log(f"J0={J0:.2f} eps={eps:g} linear share of true variance {eps ** 2 * (ga @ gb) / var_true:.3f}")

# ------------------------------------------------------------------ stage 2: pool and true scores
fp = os.path.join(out, 'pool.npz')
if os.path.exists(fp):
    b = np.load(fp)
    Zp, true = b['Z'], b['true']
else:
    Zp = rng.standard_normal((cfg['pool'], cfg['p']))
    true = true_score(phi0[None] + eps * Zp @ P.T)
    np.savez(fp, Z=Zp, true=true)
phis = phi0[None] + eps * Zp @ P.T
lin_r = np.corrcoef(true, Zp @ g)[0, 1]
log(f"pool {len(true)}: true score sd {np.std(true):.2f} (gradient samples gave {np.sqrt(var_true):.2f}); corr(true, linear "
    f"prediction) {lin_r:.3f}; E[tau] of the linear prediction against the truth "
    f"{kendall_subsets(true, Zp @ g, cfg['subset_k'], cfg['n_subsets'], rng).mean():.3f}")
log(f"[{time.time() - T0:.0f}s]")


if cfg.get('stop_after_pool'):
    sys.exit(0)


# ------------------------------------------------------------------ stage 3: data
def ckpt_family(path):
    return FinalLayerFamily(path, cfg['p'], cfg['basis_seed'])


def get_data(key):
    f = os.path.join(out, f'data_{key}.npz')
    if os.path.exists(f):
        return dict(np.load(f))
    spec = cfg['data'][key]
    if spec['source'] == 'uniform':
        d = collect(cfg['task'], uniform_behaviour(task.act_dim, spec['seed']), spec['n'], spec['seed'])
    elif spec['source'] == 'base':
        d = collect(cfg['task'], family_behaviour(fam, phi0), spec['n'], spec['seed'], spec['noise'])
    elif spec['source'] == 'ckpts':
        parts = []
        for i, c in enumerate(spec['ckpts']):
            fc = ckpt_family(c)
            parts.append(collect(cfg['task'], family_behaviour(fc, fc.phi0), spec['n'] // len(spec['ckpts']),
                                 spec['seed'] + i, spec['noise']))
        d = {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}
    np.savez(f, **d)
    log(f"   data {key}: {len(d['obs'])} transitions, {int(d['done'].sum())} terminations")
    return d


heldout = get_data('heldout')
Xh = torch.as_tensor(np.concatenate([heldout['obs'], heldout['act']], 1))
Yh = torch.as_tensor(np.concatenate([heldout['next_obs'] - heldout['obs'], heldout['rew'][:, None]], 1))


# ------------------------------------------------------------------ stage 4: models
def corruption(spec):
    if not spec:
        return None, None
    crng = np.random.default_rng(spec.get('seed', 0))
    if spec['kind'] == 'shrink_actions':          # action effects shrunk by kappa in a random half of the dims
        dims = torch.as_tensor(crng.choice(task.act_dim, task.act_dim // 2, replace=False))
        k = spec['kappa']

        def at(obs, a):
            a = a.clone()
            a[..., dims] = k * a[..., dims]
            return a
        return at, None
    if spec['kind'] == 'shrink_region':           # same, only where one observation coordinate is above its median
        dims = torch.as_tensor(crng.choice(task.act_dim, task.act_dim // 2, replace=False))
        c = spec['coord']
        thr = float(np.median(heldout['obs'][:, c]))
        k = spec['kappa']

        def at(obs, a):
            a = a.clone()
            m = (obs[..., c] > thr).unsqueeze(-1) & torch.zeros_like(a, dtype=torch.bool).index_fill_(-1, dims, True)
            return torch.where(m, k * a, a)
        return at, None
    if spec['kind'] == 'reward_noise':            # a fixed random smooth function added to the reward head
        v = torch.as_tensor(crng.standard_normal(task.obs_dim) / np.sqrt(task.obs_dim), dtype=torch.float32)
        sd = float(heldout['rew'].std()) * spec['scale']
        return None, (lambda obs, r: r + sd * torch.tanh(obs @ v))
    raise ValueError(spec['kind'])


def get_model(tr):
    f = os.path.join(out, f"model_{tr['name']}.pt")
    if os.path.exists(f):
        return torch.load(f)
    d = get_data(tr['data'])
    m = Ensemble(task.obs_dim, task.act_dim, cfg['E'], tr.get('hidden', 200), tr.get('layers', 4), cfg['term'])
    t = time.time()
    snaps = train(m, d, tr['steps'], snapshots=tr.get('snapshots', []), seed=tr.get('seed', 0))
    torch.save(snaps, f)
    log(f"   trained {tr['name']} on {tr['data']} for {tr['steps']} steps in {time.time() - t:.0f}s")
    return snaps


fr = os.path.join(out, cfg.get('results_name', 'results.jsonl'))
rows_old = {r['model']: r for r in map(json.loads, open(fr))} if os.path.exists(fr) else {}
done = set(rows_old)


def finite_eps(score, seed0):
    """Finite-eps predictor: the model scored at the policies of the true gradient sample (one common-random-number
    seed set at a time), correlated with the true scores there. It estimates the correlation of true and model
    scores across the whole family, linear and non-linear parts together, from real evaluations already spent on
    the gradient. As eps -> 0 with J smooth it tends to the gradient alignment."""
    sc = np.array([score(phis_g, seed0 + j) for j in range(cfg['pool_seed_sets'])])
    c = float(np.mean([np.corrcoef(sg, q)[0, 1] for q in sc]))
    return dict(fin_corr=c, fin_pred=float(arcsin_tau(c))), sc


k = -1
for tr in cfg['trainings']:
    variants = [(s, None) for s in tr.get('snapshots', [])] + [(tr['steps'], c) for c in tr.get('corruptions', [None])]
    for step, corr in variants:
        k += 1
        name = f"{tr['name']}@{step}" + (f"+{corr['kind']}{corr.get('kappa', corr.get('scale', ''))}" if corr else '')
        if name in done and (name not in rows_old or 'fin_corr' in rows_old[name]):
            continue
        snaps = get_model(tr)
        bounds = None
        if cfg.get('clamp_margin') is not None:     # training data's observation range, widened by the margin
            o = get_data(tr['data'])['obs']
            lo, hi = o.min(0), o.max(0)
            w = cfg['clamp_margin'] * (hi - lo)
            bounds = (torch.as_tensor(lo - w), torch.as_tensor(hi + w))
        m = Ensemble(task.obs_dim, task.act_dim, cfg['E'], tr.get('hidden', 200), tr.get('layers', 4), cfg['term'])
        m.load_state_dict(snaps[step])
        m.eval()
        at, rt = corruption(corr)
        t = time.time()
        score = lambda ph, seed: model_returns(m, fam, np.asarray(ph), init_obs, cfg['H'], seed,
                                               act_transform=at, reward_transform=rt, obs_bounds=bounds)
        fpath = os.path.join(out, 'scores', name.replace('/', '_') + '.npz')
        if name in rows_old:     # evaluated before the finite-eps predictor existed: add it to the stored row
            fin, fsc = finite_eps(score, 10 ** 6 + 1000 * k)
            R = [json.loads(l) for l in open(fr)]
            for r in R:
                if r['model'] == name:
                    r.update(fin)
            with open(fr + '.tmp', 'w') as f:
                f.writelines(json.dumps(r) + '\n' for r in R)
            os.replace(fr + '.tmp', fr)
            rows_old[name].update(fin)
            if cfg.get('save_scores') and os.path.exists(fpath):
                np.savez(fpath, **dict(np.load(fpath)), fin_scores=fsc)
            log(f"   {name:40s} finite-eps corr {fin['fin_corr']:+.3f} -> predicted {fin['fin_pred']:+.3f} "
                f"measured {rows_old[name]['tau']:+.3f}  [{time.time() - t:.0f}s, added to the stored row]")
            continue
        base_seed = 1000 * (len(done) + 1)
        gha, ghb, sm = grad_halves(lambda ph: score(ph, base_seed + 1), phi0, P, eps, cfg['M_model'], rng)
        rho_eff = effective_alignment(ga, gb, gha, ghb, eps, var_true, np.var(sm))
        rho_hat = debiased_cosine(ga, gb, gha, ghb)
        share_model = eps ** 2 * (gha @ ghb) / np.var(sm)
        taus, vobs, pools = [], [], []
        for s in range(cfg['pool_seed_sets']):
            sc = score(phis, base_seed + 10 + s)
            pools.append(sc)
            taus.append(kendall_subsets(true, sc, cfg['subset_k'], cfg['n_subsets'], rng).mean())
            vobs.append(np.var(sc))
        msc = np.mean(pools, 0)
        row = dict(model=name, data=tr['data'], step=step, corruption=corr, rho_eff=rho_eff, rho_hat=rho_hat,
                   share_model=float(share_model), tau=float(np.mean(taus)), tau_sets=[float(x) for x in taus],
                   pred=float(arcsin_tau(rho_eff)), pool_corr=float(np.mean([np.corrcoef(true, q)[0, 1] for q in pools])),
                   var_obs=float(np.mean(vobs)), var_grad_samples=float(np.var(sm)),
                   onestep_mse=m.mse(Xh, Yh), value_err=float(np.mean(np.abs(msc - true))),
                   J0_model=float(score(phi0[None], base_seed + 3)[0]))
        fin, fsc = finite_eps(score, 10 ** 6 + 1000 * k)
        row.update(fin, sec=round(time.time() - t))
        open(fr, 'a').write(json.dumps(row) + '\n')
        if cfg.get('save_scores'):
            os.makedirs(os.path.join(out, 'scores'), exist_ok=True)
            np.savez(fpath, pools=np.array(pools), grad_scores=sm, gha=gha, ghb=ghb, fin_scores=fsc)
        done.add(name)
        log(f"   {name:40s} rho_eff {rho_eff:+.3f} (cosine {rho_hat:+.3f}, model linear share {share_model:.2f}) -> predicted "
            f"{row['pred']:+.3f} (finite-eps {row['fin_pred']:+.3f}) measured {row['tau']:+.3f}  one-step {row['onestep_mse']:.4f}  value err {row['value_err']:.1f}  [{row['sec']}s]")

rows = [json.loads(l) for l in open(fr)]
ok = rows
for key, lab in (('pred', 'arcsin rho_eff'), ('fin_pred', 'finite-eps')):
    c = calibration([r[key] for r in ok], [r['tau'] for r in ok])
    log(f"summary ({lab}): {len(ok)} models; r={c['r']:.3f} slope={c['slope']:.2f} "
        f"intercept={c['intercept']:+.3f} mean gap={c['gap']:.3f}")
log(f"[{time.time() - T0:.0f}s total]")
