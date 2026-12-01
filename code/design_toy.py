"""
Derivation G: a data-collection rule for training world models that will be used to rank policies.

Finite-data least squares on x' = A x + B a + w. Candidate checkpoints differ by action offsets b ~ N(0, Sigma_e).
The model's action gradient v_hat = c'B_hat has error covariance (sw^2 |c|^2 / N) Sigma_a^{-1}, so by the arcsin law
    E[tau] ~ (2/pi) arcsin( sqrt( S / (S + nu) ) ),  S = v' Sigma_e v,  nu = (sw^2 |c|^2 / N) tr(Sigma_e Sigma_a^{-1}).
Minimizing tr(Sigma_e Sigma_a^{-1}) under a fixed action-noise budget tr(Sigma_a) = m gives
    Sigma_a  proportional to  Sigma_e^{1/2}.
Collecting data that matches the checkpoint spread (Sigma_a ∝ Sigma_e) gives the same nu as isotropic noise.
"""
import numpy as np
from scipy.stats import kendalltau

rng = np.random.default_rng(3)
n, m, N, sw, n_ck, reps = 8, 4, 60, 1.0, 30, 1500
spread = np.array([9.0, 1.0, 0.1, 0.01])                # checkpoint offsets vary mostly along action dim 0


def norm(d):
    return d * m / d.sum()


designs = {
    'isotropic': norm(np.ones(m)),
    'matched (∝ Sigma_e)': norm(spread),
    'square root (∝ Sigma_e^1/2)': norm(np.sqrt(spread)),
    'inverse (∝ Sigma_e^-1/2)': norm(1 / np.sqrt(spread)),
}

A = rng.standard_normal((n, n)) / np.sqrt(n)
c = rng.standard_normal(n)
for name, sa in designs.items():
    taus, preds, realized = [], [], []
    nu = sw**2 * (c @ c) / N * np.sum(spread / sa)
    for _ in range(reps):
        B = rng.standard_normal((n, m))
        v = B.T @ c
        X = rng.standard_normal((n, N))
        Aa = rng.standard_normal((m, N)) * np.sqrt(sa)[:, None]
        Y = A @ X + B @ Aa + sw * rng.standard_normal((n, N))
        Z = np.vstack([X, Aa])
        W = np.linalg.lstsq(Z.T, Y.T, rcond=None)[0].T
        vh = c @ W[:, n:]
        b = rng.standard_normal((n_ck, m)) * np.sqrt(spread)
        taus.append(kendalltau(b @ v, b @ vh)[0])
        S = v @ (spread * v)
        preds.append(2 / np.pi * np.arcsin(np.sqrt(S / (S + nu))))
        rc = (v * spread) @ vh / np.sqrt(S * (vh * spread) @ vh)
        realized.append(2 / np.pi * np.arcsin(rc))
    print(f"{name:30s} tr(Se Sa^-1)={np.sum(spread/sa):6.2f}   mean tau {np.mean(taus):.3f} ± {np.std(taus)/np.sqrt(reps):.3f}   design formula {np.mean(preds):.3f}   arcsin of realized cosine {np.mean(realized):.3f}")

print("\nGlobal lemma check (R4): affine order-equivalence on trajectory-level mixtures")
# two affine functionals on the simplex of mixtures over K base policies; order agreement on random mixtures
K = 6
J = rng.standard_normal(K)
for label, Jh in (("Jh = 2J + 1", 2 * J + 1), ("Jh = J + small perturbation", J + 0.05 * rng.standard_normal(K))):
    M = rng.dirichlet(np.ones(K), size=3000)
    t = kendalltau(M @ J, M @ Jh)[0]
    t_base = kendalltau(J, Jh)[0]
    print(f"   {label:30s} tau on the {K} base policies {t_base:+.3f}; tau on 3000 mixtures {t:+.3f}")
