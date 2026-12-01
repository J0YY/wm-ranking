"""Derivation C toy: action-correlated distractors in a linear-Gaussian world.

agent part x, distractor part y; confounder c drives both the operator's action and the distractor.
  a  = K x + G c + eps        (eps: policy sampling noise / dither, independent of c)
  x' = A x + B a + n_x
  y' = F y + D c + n_y        (distractor: NOT caused by a)
Claims:
  C1 even with true action labels, regressing o' on (o, a) learns a spurious action effect on y
     equal to D Cov(c,a|o) Var(a|o)^-1, so under do(a) the model moves the distractor
  C2 a label-free linear LAM (top-k PCA of the frame-change residual) mixes in the distractor;
     alignment with the true action falls as the correlation grows
  C3 regressing the frame change on the action INNOVATION eps (instrument) recovers the causal effect
"""
import numpy as np
rng = np.random.default_rng(0)
dx, dy, da, N = 6, 6, 2, 200000
A = 0.9 * np.linalg.qr(rng.standard_normal((dx, dx)))[0]
F = 0.9 * np.linalg.qr(rng.standard_normal((dy, dy)))[0]
B = rng.standard_normal((dx, da))
D = 1.5 * rng.standard_normal((dy, da))
K = 0.3 * rng.standard_normal((da, dx))

print(f"{'conf. strength g':>16s}{'corr(a,c|o)':>13s}{'spurious a->y (OLS)':>21s}{'a->y (IV, eps)':>16s}"
      f"{'B err OLS':>11s}{'B err IV':>10s}{'LAM align':>11s}")
for g in [0.0, 0.5, 1.0, 2.0]:
    x = rng.standard_normal((dx, N)); y = rng.standard_normal((dy, N))
    c = rng.standard_normal((da, N)); eps = 0.5 * rng.standard_normal((da, N))
    a = K @ x + g * c + eps
    x2 = A @ x + B @ a + 0.1 * rng.standard_normal((dx, N))
    y2 = F @ y + D @ c + 0.1 * rng.standard_normal((dy, N))
    o, o2 = np.vstack([x, y]), np.vstack([x2, y2])
    # C1: supervised action-conditioned model, OLS of o' on [o; a]
    Xr = np.vstack([o, a])
    Wfull = o2 @ Xr.T @ np.linalg.inv(Xr @ Xr.T)
    Ba_hat = Wfull[:, -da:]                     # learned action effect on (x', y')
    spur = np.linalg.norm(Ba_hat[dx:]) / np.linalg.norm(B)
    Berr = np.linalg.norm(Ba_hat[:dx] - B) / np.linalg.norm(B)
    # C3: IV with the innovation eps (residualize o' on o first)
    Wo = o2 @ o.T @ np.linalg.inv(o @ o.T)
    R = o2 - Wo @ o
    Biv = R @ eps.T @ np.linalg.inv(eps @ eps.T)
    spur_iv = np.linalg.norm(Biv[dx:]) / np.linalg.norm(B)
    Berr_iv = np.linalg.norm(Biv[:dx] - B) / np.linalg.norm(B)
    # C2: linear LAM = top-da principal subspace of the residual R; how well does it encode a's innovation?
    U = np.linalg.svd(R @ R.T / N)[0][:, :da]
    z = U.T @ R
    ainn = a - (a @ o.T @ np.linalg.inv(o @ o.T)) @ o     # action residual given o (what a LAM can encode)
    Wz = ainn @ z.T @ np.linalg.inv(z @ z.T)
    align = 1 - np.sum((ainn - Wz @ z)**2) / np.sum(ainn**2)   # R^2 of decoding a from latent
    # partial correlation of a and c given o (first coords)
    cr = np.corrcoef(ainn[0], (c - (c @ o.T @ np.linalg.inv(o @ o.T)) @ o)[0])[0, 1]
    print(f"{g:16.1f}{cr:13.2f}{spur:21.3f}{spur_iv:16.3f}{Berr:11.3f}{Berr_iv:10.3f}{align:11.3f}")
