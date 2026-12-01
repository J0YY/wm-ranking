"""B6: 3-seed check of the rollout comparison (isotropic vs normal-projected context noise)."""
import numpy as np, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import manifold_toy as mt

Dn = mt.Dn

def tangents_batch(x):
    h = np.tanh(mt.G1 @ x)
    Jx = np.einsum('ij,jn,jk->nik', mt.G2, 1 - h**2, mt.G1)
    return np.linalg.qr(Jx)[0]

def rollout(model, rng, eps=0.02, H=60, n=300):
    x = np.stack([rng.uniform(-1.5, 1.5, n), rng.uniform(-0.7, 0.7, n)])
    z = mt.embed(x)
    for t in range(H):
        z = model.f(z)[0] + eps * rng.standard_normal(z.shape)
        x = mt.true_step(x)
    e = z - mt.embed(x); Tb = tangents_batch(x)
    eT = np.einsum('nij,nkj,kn->in', Tb, Tb, e)
    return np.median(np.linalg.norm(e - eT, axis=0)), np.median(np.linalg.norm(eT, axis=0))

print(f"{'arch':9s}{'sigma':>6s}{'noise':>13s}{'1-step':>14s}{'normErr60':>16s}{'tanErr60':>16s}")
for residual, sigs in [(True, [0.03, 0.1]), (False, [0.03])]:
    for sig in sigs:
        for mode in ['isotropic', 'normal-proj']:
            os_, en, et = [], [], []
            for seed in range(3):
                rng = np.random.default_rng(100 + seed)
                model = mt.MLP(np.random.default_rng(seed), Dn, 128, residual)
                for it in range(5000):
                    idx = rng.integers(0, mt.Ntr, 256)
                    n = rng.standard_normal((Dn, 256)) * sig
                    if mode == 'normal-proj':
                        Tb = mt.T_est[idx]
                        n = n - np.einsum('bij,bkj,kb->ib', Tb, Tb, n)
                    model.step(mt.Ztr[:, idx] + n, mt.Ztr1[:, idx], lr=2e-3)
                a, b = rollout(model, rng)
                os_.append(mt.one_step_err(model)); en.append(a); et.append(b)
            f = lambda v: f"{np.mean(v):.3f}±{np.std(v):.3f}"
            print(f"{'residual' if residual else 'plain':9s}{sig:6.2f}{mode:>13s}{f(os_):>14s}{f(en):>16s}{f(et):>16s}", flush=True)
