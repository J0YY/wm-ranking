"""Gradient estimators in a perturbation subspace and the debiased alignment (spec Section 5).

All gradients are expressed in subspace coordinates: for an orthonormal basis P (D x p) and Sigma = P P^T,
the Sigma-cosine between two parameter-space gradients equals the plain cosine between P^T g and P^T g_hat.
"""
import numpy as np


def subspace_fd(score, phi0, P, h):
    """Antithetic finite differences along the p columns of P.

    score: callable mapping a (B, D) array of policy parameters to (B,) scores. Any common random numbers
    must be fixed inside `score`, so that all 2p evaluations share them.
    Returns the (p,) estimate of P^T grad J(phi0).
    """
    p = P.shape[1]
    phis = np.concatenate([phi0[None] + h * P.T, phi0[None] - h * P.T], 0)
    s = np.asarray(score(phis), dtype=float)
    return (s[:p] - s[p:]) / (2 * h)


def cosine(a, b):
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def debiased_cosine(ga, gb, gha, ghb):
    """Alignment from two independent halves of the random numbers on each side.

    Cross-half inner products are unbiased for <g, g>, <g_hat, g_hat> and <g, g_hat>. For a noise-free side pass
    the same vector twice. Returns nan when a cross-half squared norm is not positive (noise dominates).
    """
    num = 0.5 * (ga @ ghb + gb @ gha)
    n1, n2 = ga @ gb, gha @ ghb
    if n1 <= 0 or n2 <= 0:
        return float('nan')
    return float(num / np.sqrt(n1 * n2))


def smoothed_grad_halves(score, phi0, P, eps, M, rng, Z=None):
    """Gaussian-smoothed gradient at scale eps from M antithetic pairs, split into two independent halves.

    g_eps = E[J(phi0 + eps P z) z] / eps is the best linear predictor of J across the family N(phi0, eps^2 P P^T)
    (Stein's lemma), so it is the gradient the first-order law needs when J is rough at scales below eps.
    Returns (g_a, g_b, scores) where scores holds all 2M evaluations (their variance estimates the family spread).
    Z (M x p) can be passed in so the caller keeps the sample; by default it is drawn from rng.
    """
    Z = rng.standard_normal((M, P.shape[1])) if Z is None else Z
    s = np.asarray(score(np.concatenate([phi0[None] + eps * Z @ P.T, phi0[None] - eps * Z @ P.T])), dtype=float)
    d = (s[:M] - s[M:])[:, None] * Z / (2 * eps)
    return d[:M // 2].mean(0), d[M // 2:].mean(0), s


def effective_alignment(ga, gb, gha, ghb, eps, var_true, var_model):
    """Predicted correlation of true and model scores across the family through their linear parts.

    eps^2 <g, g_hat> / (sd J * sd J_hat), with <g, g_hat> estimated from independent halves. It equals the
    debiased cosine times sqrt(linear share of true variance) times sqrt(linear share of model variance), so
    roughness of J and rollout noise in J_hat both enter as attenuation.
    """
    return float(eps ** 2 * 0.5 * (ga @ ghb + gb @ gha) / np.sqrt(var_true * var_model))


def regression_grad_halves(score, phi0, P, eps, M, rng, Z=None):
    """Best linear predictor of J across the family N(phi0, eps^2 P P^T), fitted by least squares on 2M samples
    (M antithetic pairs), split into two independent halves of M/2 pairs each.

    It estimates the same smoothed gradient as smoothed_grad_halves (Stein's lemma), but the linear part of J is
    fitted exactly instead of averaged through z z^T, so for a linear J the error is zero and in general only the
    non-linear residual adds noise. Antithetic pairs make the intercept and the slope orthogonal.
    Returns (g_a, g_b, scores) like smoothed_grad_halves, and takes Z the same way.
    """
    p = P.shape[1]
    Z = rng.standard_normal((M, p)) if Z is None else Z
    s = np.asarray(score(np.concatenate([phi0[None] + eps * Z @ P.T, phi0[None] - eps * Z @ P.T])), dtype=float)
    d = 0.5 * (s[:M] - s[M:]) / eps            # antithetic half-differences, linear part z^T g exactly
    h = M // 2
    fit = lambda Zh, dh: np.linalg.lstsq(Zh, dh, rcond=None)[0]
    return fit(Z[:h], d[:h]), fit(Z[h:], d[h:]), s
