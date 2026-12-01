"""
Derivation E: local characterization and the arcsin law for world-model rankings of nearby checkpoints.

Checkpoints are softmax tilts of a base policy mu: pi_theta(a|s) ∝ mu(a|s) exp(theta(s,a)), theta = eps * u,
u ~ N(0, Sigma). True and model policy gradients at mu:
    g(s,a)  = d(s)  mu(a|s) A(s,a)  / (1-gamma)
    gh(s,a) = dh(s) mu(a|s) Ah(s,a) / (1-gamma)       (model's own occupancy and advantage)
Claims (as eps -> 0):
  E1  E[Kendall tau(true, model)] = (2/pi) arcsin(rho_Sigma(g, gh)) for any number of checkpoints
  E2  with Monte Carlo noise of sd sig per model estimate:
      E[tau] = (2/pi) arcsin( rho_Sigma * sqrt(S / (S + sig^2)) ),  S = eps^2 gh' Sigma gh
  E3  rho = 1  <=>  gh = kappa g (kappa > 0)  <=>  occupancy-weighted gain dh(s)Ah(s,.) / (d(s)A(s,.)) uniform
"""
import os
import numpy as np
from scipy.stats import kendalltau
from ranking_toy import make_mdp, make_policies, corrupt, occupancy, policy_eval, S, A, gamma

rng = np.random.default_rng(5)


def J(P, r, pi, rho0):
    return rho0 @ policy_eval(P, r, pi)[0]


def tilt(mu, theta):
    z = np.log(mu + 1e-12) + theta
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def grad(P, r, mu, rho0):
    d = occupancy(P, mu, rho0)
    V, Q = policy_eval(P, r, mu)
    return d[:, None] * mu * (Q - V[:, None]) / (1 - gamma)


def rho_sigma(g, gh, L):
    """cosine in the Sigma = L L^T metric; inputs flattened"""
    a, b = L.T @ g.ravel(), L.T @ gh.ravel()
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b), b @ b


P, r, rho0 = make_mdp(rng)
mu = make_policies(P, r, rng, K=1, noise=1.0, beta=2.0)[0]
g = grad(P, r, mu, rho0)

# finite-difference check of the gradient formula
u = rng.standard_normal((S, A))
h = 1e-5
fd = (J(P, r, tilt(mu, h * u), rho0) - J(P, r, tilt(mu, -h * u), rho0)) / (2 * h)
print(f"gradient check: finite difference {fd:.6f}, formula {np.sum(g * u):.6f}")


def run(models, L, eps, n_ck=12, draws=40, noise_sd=0.0):
    rows = []
    for (Ph, rh) in models:
        gh = grad(Ph, rh, mu, rho0)
        rho, Sgh = rho_sigma(g, gh, L)
        taus = []
        for _ in range(draws):
            U = [(L @ rng.standard_normal(S * A)).reshape(S, A) for _ in range(n_ck)]
            Jt = [J(P, r, tilt(mu, eps * u), rho0) for u in U]
            Jh = np.array([J(Ph, rh, tilt(mu, eps * u), rho0) for u in U])
            if noise_sd: Jh = Jh + noise_sd * rng.standard_normal(n_ck)
            taus.append(kendalltau(Jt, Jh)[0])
        if noise_sd:
            att = np.sqrt(eps**2 * Sgh / (eps**2 * Sgh + noise_sd**2))
            pred = 2 / np.pi * np.arcsin(rho * att)
        else:
            pred = 2 / np.pi * np.arcsin(rho)
        rows.append((rho, pred, np.mean(taus), np.std(taus) / np.sqrt(draws)))
    return np.array(rows)


models = []
for _ in range(60):
    Ph, rh = corrupt(P, r, rng, rng.uniform(0, .4), rng.uniform(0, .9), rng.uniform(0, .3))
    models.append((Ph, rh))

I = np.eye(S * A)
print("\nE1  isotropic perturbations, eps=0.01: predicted vs measured mean Kendall tau")
R = run(models, I, 0.01)
print(f"   60 models, rho range {R[:,0].min():.2f}..{R[:,0].max():.2f}")
print(f"   mean |predicted - measured| = {np.mean(np.abs(R[:,1]-R[:,2])):.3f}  (mean sampling se {R[:,3].mean():.3f})")
print(f"   correlation(predicted, measured) = {np.corrcoef(R[:,1], R[:,2])[0,1]:.3f}")
for i in np.argsort(R[:, 0])[::12]:
    print(f"   rho={R[i,0]:+.3f}  predicted {R[i,1]:+.3f}  measured {R[i,2]:+.3f} ± {R[i,3]:.3f}")
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arcsin_rows.npy'), R)

print("\nE1b anisotropic perturbations (random covariance), eps=0.01")
Lr = rng.standard_normal((S * A, S * A)) / np.sqrt(S * A) + np.diag(rng.uniform(0, 2, S * A))
R2 = run(models[:30], Lr, 0.01)
print(f"   mean |predicted - measured| = {np.mean(np.abs(R2[:,1]-R2[:,2])):.3f}  (mean se {R2[:,3].mean():.3f}); corr {np.corrcoef(R2[:,1], R2[:,2])[0,1]:.3f}")

print("\nE2  Monte Carlo noise on model scores, attenuated law")
for nsd in (0.0005, 0.002):
    R3 = run(models[:30], I, 0.01, noise_sd=nsd)
    print(f"   noise sd {nsd}: mean |pred - meas| = {np.mean(np.abs(R3[:,1]-R3[:,2])):.3f} (se {R3[:,3].mean():.3f}); corr {np.corrcoef(R3[:,1], R3[:,2])[0,1]:.3f}")

print("\nE4  where the first-order law breaks: same models, larger steps")
for eps in (0.05, 0.2, 0.5):
    R4 = run(models[:30], I, eps, draws=20)
    print(f"   eps={eps}: mean |pred - meas| = {np.mean(np.abs(R4[:,1]-R4[:,2])):.3f}")

print("\nHow demanding the law is: alignment needed for a target tau")
for t in (0.5, 0.8, 0.9, 0.95):
    print(f"   tau={t}: rho >= {np.sin(np.pi * t / 2):.3f}")
