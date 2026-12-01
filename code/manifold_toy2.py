"""B5: sigma sweep. Prediction: normal-projected noise is unbiased only while the
noise radius stays below the manifold's reach; isotropic noise pays a tangent
shrinkage bias at every sigma. Both get normal contraction."""
import numpy as np
import manifold_toy as mt   # reuses embedding, MLP, data (module runs its B1-B4 prints on import)

rng = np.random.default_rng(3)
Dn = mt.Dn

def tangents_batch(x):               # x (2,n) -> (n,Dn,2)
    h = np.tanh(mt.G1 @ x)
    Jx = np.einsum('ij,jn,jk->nik', mt.G2, 1 - h**2, mt.G1)
    return np.linalg.qr(Jx)[0]

def amp(model, n=200):
    idx = rng.integers(0, mt.Ntr, n)
    Tb = tangents_batch(mt.xs[:, idx]); out = []
    for k, i in enumerate(idx):
        PN = np.eye(Dn) - Tb[k] @ Tb[k].T
        out.append(np.linalg.norm(PN @ model.jac(mt.Ztr[:, i:i+1]) @ PN, 2))
    return np.median(out)

def rollout(model, eps=0.02, H=60, n=200):
    x = np.stack([rng.uniform(-1.5, 1.5, n), rng.uniform(-0.7, 0.7, n)])
    z = mt.embed(x)
    for t in range(H):
        z = model.f(z)[0] + eps * rng.standard_normal(z.shape)
        x = mt.true_step(x)
    e = z - mt.embed(x); Tb = tangents_batch(x)
    eT = np.einsum('nij,nkj,kn->in', Tb, Tb, e)
    return np.median(np.linalg.norm(e - eT, axis=0)), np.median(np.linalg.norm(eT, axis=0))

print("\nB5 sigma sweep, 6000 Adam steps each, rollout H=60 with eps=0.02")
print(f"{'arch':9s}{'noise':18s}{'sigma':>6s}{'amp':>7s}{'1-step':>8s}{'normErr60':>11s}{'tanErr60':>10s}")
for residual in [True, False]:
    for mode in ['isotropic', 'normal-proj']:
        for sig in [0.03, 0.1, 0.3]:
            model = mt.MLP(np.random.default_rng(7), Dn, 128, residual)
            for it in range(6000):
                idx = rng.integers(0, mt.Ntr, 256)
                n = rng.standard_normal((Dn, 256)) * sig
                if mode == 'normal-proj':
                    Tb = mt.T_est[idx]
                    n = n - np.einsum('bij,bkj,kb->ib', Tb, Tb, n)
                model.step(mt.Ztr[:, idx] + n, mt.Ztr1[:, idx], lr=2e-3)
            eN, eT = rollout(model)
            print(f"{'residual' if residual else 'plain':9s}{mode:18s}{sig:6.2f}{amp(model):7.2f}"
                  f"{mt.one_step_err(model):8.3f}{eN:11.3f}{eT:10.3f}")
