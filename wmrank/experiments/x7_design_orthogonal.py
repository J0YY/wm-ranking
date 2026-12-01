"""Open question 2: why matched exploration noise ranks worse than isotropic noise in design_toy.py.

The R5 trace criterion tr(Sigma_e Sigma_a^{-1}) is the expected squared error on checkpoint gaps, and it ties the
matched and isotropic designs. Ranking depends on the cosine between v and v_hat in the Sigma_e metric, which an
error along the signal direction only rescales. Writing s = Sigma_e^{1/2} v and M = (sw^2 |c|^2 / N)
Sigma_e^{1/2} Sigma_a^{-1} Sigma_e^{1/2} for the error covariance in those coordinates, the part that rotates v_hat
is nu_perp = tr(M) - s'Ms / s's, and the prediction becomes E[tau] ~ (2/pi) arcsin sqrt(S / (S + nu_perp)).

Replays the toy's random draws exactly (same generator, same order) and prints both predictions next to the
measured tau. Run from the project root:  .venv/bin/python -m wmrank.experiments.x7_design_orthogonal
"""
import numpy as np
from scipy.stats import kendalltau

rng = np.random.default_rng(3)
n, m, N, sw, n_ck, reps = 8, 4, 60, 1.0, 30, 1500
spread = np.array([9.0, 1.0, 0.1, 0.01])
norm = lambda d: d * m / d.sum()
designs = {
    'isotropic': norm(np.ones(m)),
    'matched (∝ Sigma_e)': norm(spread),
    'square root (∝ Sigma_e^1/2)': norm(np.sqrt(spread)),
    'inverse (∝ Sigma_e^-1/2)': norm(1 / np.sqrt(spread)),
}
A = rng.standard_normal((n, n)) / np.sqrt(n)
c = rng.standard_normal(n)
print(f"{'design':30s} {'tr(Se Sa^-1)':>12s} {'measured':>9s} {'trace':>7s} {'orthogonal':>11s}")
for name, sa in designs.items():
    taus, p_tr, p_perp = [], [], []
    M = sw ** 2 * (c @ c) / N * np.diag(spread / sa)
    for _ in range(reps):
        B = rng.standard_normal((n, m))
        v = B.T @ c
        X = rng.standard_normal((n, N))
        Aa = rng.standard_normal((m, N)) * np.sqrt(sa)[:, None]
        Y = A @ X + B @ Aa + sw * rng.standard_normal((n, N))
        W = np.linalg.lstsq(np.vstack([X, Aa]).T, Y.T, rcond=None)[0].T
        vh = c @ W[:, n:]
        b = rng.standard_normal((n_ck, m)) * np.sqrt(spread)
        taus.append(kendalltau(b @ v, b @ vh)[0])
        s = np.sqrt(spread) * v
        S = s @ s
        nu_perp = np.trace(M) - s @ M @ s / S
        p_tr.append(2 / np.pi * np.arcsin(np.sqrt(S / (S + np.trace(M)))))
        p_perp.append(2 / np.pi * np.arcsin(np.sqrt(S / (S + nu_perp))))
    print(f"{name:30s} {np.sum(spread / sa):12.2f} {np.mean(taus):9.3f} {np.mean(p_tr):7.3f} {np.mean(p_perp):11.3f}")
