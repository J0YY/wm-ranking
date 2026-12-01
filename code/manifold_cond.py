"""B7: does noise-level conditioning (as in diffusion forcing / context-noise augmentation with the
level as an input) keep the off-manifold contraction at the level used at inference?
Residual MLP gets [z ; level]. Train with per-sample level in {0, 0.1} (or U[0,0.2]) and input noise of that level.
Measure off-manifold amplification and H=60 rollout error when conditioned on level 0 vs the train level."""
import numpy as np, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import manifold_toy as mt
Dn = mt.Dn

class CondMLP(mt.MLP):
    def __init__(self, rng, H=128):
        super().__init__(rng, Dn + 1, H, False)
        self.W2 = rng.standard_normal((Dn, H)) * np.sqrt(1 / H); self.b2 = np.zeros((Dn, 1))
        self.m['W2'] = 0 * self.W2; self.v['W2'] = 0 * self.W2; self.m['b2'] = 0 * self.b2; self.v['b2'] = 0 * self.b2
    def fz(self, z, lev):
        zin = np.vstack([z, np.full((1, z.shape[1]), lev) if np.isscalar(lev) else lev[None]])
        h = np.tanh(self.W1 @ zin + self.b1)
        return self.W2 @ h + self.b2 + z, h, zin
    def jac(self, z, lev):
        zin = np.vstack([z, [[lev]]]); h = np.tanh(self.W1 @ zin + self.b1)
        return self.W2 @ ((1 - h**2) * self.W1[:, :Dn]) + np.eye(Dn)
    def train_step(self, z, lev, target, lr=2e-3):
        out, h, zin = self.fz(z, lev)
        e = (out - target) / z.shape[1]
        g = {'W2': e @ h.T, 'b2': e.sum(1, keepdims=True)}
        dh = (self.W2.T @ e) * (1 - h**2); g['W1'] = dh @ zin.T; g['b1'] = dh.sum(1, keepdims=True)
        self.t += 1
        for p in self.params:
            self.m[p] = .9 * self.m[p] + .1 * g[p]; self.v[p] = .999 * self.v[p] + .001 * g[p]**2
            mh = self.m[p] / (1 - .9**self.t); vh = self.v[p] / (1 - .999**self.t)
            setattr(self, p, getattr(self, p) - lr * mh / (np.sqrt(vh) + 1e-8))

def tangents_batch(x):
    h = np.tanh(mt.G1 @ x); Jx = np.einsum('ij,jn,jk->nik', mt.G2, 1 - h**2, mt.G1)
    return np.linalg.qr(Jx)[0]

def amp(model, lev, rng, n=150):
    idx = rng.integers(0, mt.Ntr, n); Tb = tangents_batch(mt.xs[:, idx]); out = []
    for k, i in enumerate(idx):
        PN = np.eye(Dn) - Tb[k] @ Tb[k].T
        out.append(np.linalg.norm(PN @ model.jac(mt.Ztr[:, i:i+1], lev) @ PN, 2))
    return np.median(out)

def rollout(model, lev, rng, eps=0.02, H=60, n=300):
    x = np.stack([rng.uniform(-1.5, 1.5, n), rng.uniform(-.7, .7, n)]); z = mt.embed(x)
    for t in range(H):
        z = model.fz(z, lev)[0] + eps * rng.standard_normal(z.shape); x = mt.true_step(x)
    e = z - mt.embed(x); Tb = tangents_batch(x); eT = np.einsum('nij,nkj,kn->in', Tb, Tb, e)
    return np.median(np.linalg.norm(e - eT, axis=0)), np.median(np.linalg.norm(eT, axis=0))

print(f"{'training levels':22s}{'cond@0 amp':>11s}{'cond@0.1 amp':>13s}{'roll@0 norm/tan':>18s}{'roll@0.1 norm/tan':>19s}")
for name in ['clean only (0)', '{0, 0.1} 50/50', 'U[0, 0.2]', 'always 0.1']:
    outs = []
    for seed in range(3):
        rng = np.random.default_rng(200 + seed); model = CondMLP(np.random.default_rng(seed))
        for it in range(5000):
            idx = rng.integers(0, mt.Ntr, 256)
            if name.startswith('clean'): lev = np.zeros(256)
            elif name.startswith('{'): lev = 0.1 * (rng.random(256) < .5)
            elif name.startswith('U'): lev = rng.uniform(0, .2, 256)
            else: lev = np.full(256, .1)
            z = mt.Ztr[:, idx] + lev[None] * rng.standard_normal((Dn, 256))
            model.train_step(z, lev, mt.Ztr1[:, idx])
        a0, a1 = amp(model, 0.0, rng), amp(model, 0.1, rng)
        r0, r1 = rollout(model, 0.0, rng), rollout(model, 0.1, rng)
        outs.append((a0, a1, *r0, *r1))
    o = np.array(outs).mean(0)
    print(f"{name:22s}{o[0]:11.2f}{o[1]:13.2f}{o[2]:>10.3f}/{o[3]:.3f}{o[4]:>11.3f}/{o[5]:.3f}", flush=True)
