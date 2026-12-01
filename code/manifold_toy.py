"""
Toy checks for derivation B (normal/tangent split of compounding error).

  B1 linear: GD leaves the normal block W P_N exactly at initialization
  B2 closed form: isotropic context noise -> tangent shrinkage lambda/(lambda+sigma^2);
     normal-projected noise -> exact on tangent, zero on normal
  B3 nonlinear (curved manifold, MLP, numpy backprop): off-manifold amplification
     stays near its init value under clean training; normal-projected noise
     (normals from local PCA) drives it down without the one-step bias of isotropic noise
  B4 rollouts with small per-step perturbations: error growth by component
"""
import numpy as np

rng = np.random.default_rng(0)

# ------------------------------------------------------------------ B1 + B2 (linear)
D, d, N = 64, 4, 2000
U = np.linalg.qr(rng.standard_normal((D, d)))[0]          # tangent basis
PT = U @ U.T; PN = np.eye(D) - PT
# true on-manifold dynamics: slightly expanding rotation-ish map in d dims
Ad = np.linalg.qr(rng.standard_normal((d, d)))[0] * 1.02
A = U @ Ad @ U.T
X = U @ (rng.standard_normal((d, N)) * np.array([3, 2, 1, 0.5])[:, None])   # data on M
Y = A @ X

W0 = rng.standard_normal((D, D)) * np.sqrt(2.0 / D)        # Kaiming-style init
def gd(W, Xin, Yt, steps=3000, lr=0.02):
    W = W.copy()
    for _ in range(steps):
        G = (W @ Xin - Yt) @ Xin.T / Xin.shape[1]
        W -= lr * G
    return W
W = gd(W0, X, Y)
print("B1 linear GD, clean data on a 4-dim subspace of R^64:")
print(f"   ||(W-W0) P_N|| = {np.linalg.norm((W - W0) @ PN):.2e}   (normal input block never moves)")
print(f"   spectral radius of P_N W P_N: init {max(abs(np.linalg.eigvals(PN@W0@PN))):.3f}, trained {max(abs(np.linalg.eigvals(PN@W@PN))):.3f}")
print(f"   one-step error on M: {np.linalg.norm(W@X-Y)/np.linalg.norm(Y):.2e}")

Sigma = X @ X.T / N
lam = np.linalg.eigvalsh(U.T @ Sigma @ U)
sig = 1.0
W_iso = A @ Sigma @ np.linalg.inv(Sigma + sig**2 * np.eye(D))
W_nrm = A @ Sigma @ np.linalg.pinv(Sigma + sig**2 * PN)
gains_iso = np.linalg.svd(U.T @ W_iso @ U, compute_uv=False) / np.linalg.svd(Ad, compute_uv=False)
print("B2 closed-form optimum with context noise sigma=1:")
print(f"   data variances on tangent: {np.round(np.sort(lam)[::-1],2)}")
print(f"   isotropic: predicted tangent gains lambda/(lambda+s^2) = {np.round(np.sort(lam/(lam+sig**2))[::-1],3)}")
print(f"   isotropic: ||W P_N|| = {np.linalg.norm(W_iso@PN):.2e}; tangent error ||(W-A)P_T||/||A|| = {np.linalg.norm((W_iso-A)@PT)/np.linalg.norm(A):.3f}")
print(f"   normal-projected: ||W P_N|| = {np.linalg.norm(W_nrm@PN):.2e}; tangent error = {np.linalg.norm((W_nrm-A)@PT)/np.linalg.norm(A):.2e}")

# GD rate check: normal block decays like (1 - lr*sigma^2)^t with projected noise
def gd_noise(W, steps, lr, sig, proj, batch=256):
    W = W.copy(); hist = []
    for t in range(steps):
        idx = rng.integers(0, N, batch)
        xin = X[:, idx]
        n = rng.standard_normal((D, batch)) * sig
        if proj: n = PN @ n
        G = (W @ (xin + n) - A @ xin) @ (xin + n).T / batch
        W -= lr * G
        if t % 500 == 0: hist.append(np.linalg.norm(W @ PN))
    return W, hist
Wp, hp = gd_noise(W0, 3001, 0.02, 0.5, True)
print(f"   GD with normal-projected noise s=0.5, lr=0.02: ||W P_N|| every 500 steps {np.round(hp,3)}")
print(f"   predicted decay factor per 500 steps (1-lr s^2)^500 = {(1-0.02*0.25)**500:.3f}")

# ------------------------------------------------------------------ B3 nonlinear
print("\nB3 nonlinear: curved 2-dim manifold in R^32, MLP world model")
Dn, dn = 32, 2
G1 = rng.standard_normal((Dn, dn)) * 1.2
G2 = rng.standard_normal((Dn, Dn)) / np.sqrt(Dn)
def embed(x):            # x: (dn, n) -> (Dn, n), smooth curved embedding
    return G2 @ np.tanh(G1 @ x)
def true_step(x):        # nonlinear pendulum-like flow in 2d
    th, om = x
    om2 = om - 0.1 * np.sin(th) - 0.02 * om
    th2 = th + 0.1 * om2
    return np.stack([th2, om2])
def tangent(x):          # exact tangent basis at x (for measurement only)
    h = np.tanh(G1 @ x.reshape(-1))
    Jx = G2 @ ((1 - h**2)[:, None] * G1)
    return np.linalg.qr(Jx)[0]

# training data from trajectories
xs = []
for _ in range(200):
    x = rng.uniform([-2, -1], [2, 1])[:, None]
    for t in range(40):
        xs.append(x[:, 0]); x = true_step(x)
xs = np.array(xs).T
Ztr, Ztr1 = embed(xs), embed(true_step(xs))
Ntr = Ztr.shape[1]

# local PCA normals (estimated, as one would from latents)
from numpy.linalg import svd
def local_normals(Z, k=20, dt=2):
    # brute-force kNN (Ntr is modest)
    sq = (Z**2).sum(0)
    D2 = sq[:, None] + sq[None] - 2 * Z.T @ Z
    nbr = np.argsort(D2, 1)[:, :k]
    Ts = []
    for i in range(Z.shape[1]):
        Zi = Z[:, nbr[i]] - Z[:, nbr[i]].mean(1, keepdims=True)
        Ui = svd(Zi, full_matrices=False)[0][:, :dt]
        Ts.append(Ui)
    return np.array(Ts)                     # (N, Dn, dt)
T_est = local_normals(Ztr)

class MLP:
    def __init__(self, rng, Din, H, residual):
        self.W1 = rng.standard_normal((H, Din)) * np.sqrt(2 / Din); self.b1 = np.zeros((H, 1))
        self.W2 = rng.standard_normal((Din, H)) * np.sqrt(1 / H); self.b2 = np.zeros((Din, 1))
        self.res = residual
        self.params = ['W1', 'b1', 'W2', 'b2']
        self.m = {p: 0 * getattr(self, p) for p in self.params}
        self.v = {p: 0 * getattr(self, p) for p in self.params}; self.t = 0
    def f(self, z):
        h = np.tanh(self.W1 @ z + self.b1)
        return self.W2 @ h + self.b2 + (z if self.res else 0), h
    def jac(self, z):            # z: (Din,1)
        h = np.tanh(self.W1 @ z + self.b1)
        Jm = self.W2 @ ((1 - h**2) * self.W1)
        return Jm + (np.eye(len(z)) if self.res else 0)
    def step(self, zin, target, lr=1e-3):
        out, h = self.f(zin)
        e = (out - target) / zin.shape[1]
        g = {'W2': e @ h.T, 'b2': e.sum(1, keepdims=True)}
        dh = (self.W2.T @ e) * (1 - h**2)
        g['W1'] = dh @ zin.T; g['b1'] = dh.sum(1, keepdims=True)
        self.t += 1
        for p in self.params:
            self.m[p] = 0.9 * self.m[p] + 0.1 * g[p]
            self.v[p] = 0.999 * self.v[p] + 0.001 * g[p]**2
            mh = self.m[p] / (1 - 0.9**self.t); vh = self.v[p] / (1 - 0.999**self.t)
            setattr(self, p, getattr(self, p) - lr * mh / (np.sqrt(vh) + 1e-8))
        return np.mean((out - target)**2)

def normal_amp(model, Z, xs, n=200):
    """off-manifold amplification: ||P_N J P_N||_2 at data points, exact normals"""
    idx = rng.integers(0, Z.shape[1], n); vals = []
    for i in idx:
        Tb = tangent(xs[:, i:i+1]); PNi = np.eye(Dn) - Tb @ Tb.T
        vals.append(np.linalg.norm(PNi @ model.jac(Z[:, i:i+1]) @ PNi, 2))
    return np.median(vals)

def one_step_err(model, n=2000):
    x = np.stack([rng.uniform(-2, 2, n), rng.uniform(-1, 1, n)])
    z, z1 = embed(x), embed(true_step(x))
    return np.sqrt(np.mean((model.f(z)[0] - z1)**2)) / np.sqrt(np.mean((z1 - z)**2))

results = {}
for residual in [False, True]:
    for mode in ['clean', 'isotropic', 'normal-projected (local PCA)']:
        mrng = np.random.default_rng(7)
        model = MLP(mrng, Dn, 128, residual)
        amps = [normal_amp(model, Ztr, xs)]
        sig = 0.3
        for it in range(6000):
            idx = rng.integers(0, Ntr, 256)
            zin = Ztr[:, idx].copy()
            if mode != 'clean':
                n = rng.standard_normal((Dn, 256)) * sig
                if mode.startswith('normal'):
                    Tb = T_est[idx]                                  # (B, Dn, dt)
                    n = n - np.einsum('bij,bkj,kb->ib', Tb, Tb, n)   # remove tangent part
                zin = zin + n
            model.step(zin, Ztr1[:, idx], lr=2e-3)
            if (it + 1) % 2000 == 0: amps.append(normal_amp(model, Ztr, xs))
        results[(residual, mode)] = model
        print(f"   {'residual' if residual else 'plain   '} {mode:30s} off-manifold amp (init->2k->4k->6k): "
              f"{' -> '.join(f'{a:.2f}' for a in amps)}; one-step rel err {one_step_err(model):.3f}")

# ------------------------------------------------------------------ B4 rollouts
print("\nB4 rollouts (H=60) with per-step perturbation eps*N(0,I) injected into the model state")
def rollout_err(model, eps, H=60, n=100):
    x = np.stack([rng.uniform(-1.5, 1.5, n), rng.uniform(-0.7, 0.7, n)])
    z = embed(x); errN, errT = [], []
    for t in range(H):
        z = model.f(z)[0] + eps * rng.standard_normal(z.shape)
        x = true_step(x); zt = embed(x)
        e = z - zt
        eN = []; eT = []
        for i in range(n):
            Tb = tangent(x[:, i:i+1]); et = Tb @ (Tb.T @ e[:, i:i+1])
            eT.append(np.linalg.norm(et)); eN.append(np.linalg.norm(e[:, i:i+1] - et))
        errN.append(np.median(eN)); errT.append(np.median(eT))
    return np.array(errN), np.array(errT)
for (residual, mode), model in results.items():
    eN, eT = rollout_err(model, 0.02)
    print(f"   {'residual' if residual else 'plain   '} {mode:30s} normal err t=10/30/60: "
          f"{eN[9]:.3f}/{eN[29]:.3f}/{eN[59]:.3f}   tangent err: {eT[9]:.3f}/{eT[29]:.3f}/{eT[59]:.3f}")
