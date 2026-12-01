"""Kendall tau pools, arcsin predictions and the rollout-noise correction (spec Section 5)."""
import numpy as np


def kendall_subsets(true, model, k=20, n_subsets=500, rng=None):
    """Kendall tau between true and model scores on n_subsets random k-subsets of a pool. Returns (n_subsets,).

    Scores are continuous, so ties are ignored (tau-a equals tau-b).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    true, model = np.asarray(true), np.asarray(model)
    idx = np.stack([rng.choice(len(true), k, replace=False) for _ in range(n_subsets)])
    t, m = true[idx], model[idx]
    st = np.sign(t[:, :, None] - t[:, None, :])
    sm = np.sign(m[:, :, None] - m[:, None, :])
    iu = np.triu_indices(k, 1)
    return (st * sm)[:, iu[0], iu[1]].mean(1)


def arcsin_tau(rho):
    return 2 / np.pi * np.arcsin(np.clip(rho, -1, 1))


def attenuation(var_obs, sig2):
    """sqrt(S / (S + sig2)) with S = var_obs - sig2.

    var_obs: variance of observed model scores across the pool. sig2: effective per-policy noise variance, defined
    as half the variance of the noise in a gap between two pool policies. That definition covers independent
    sampling (sig2 = per-policy variance) and common random numbers (sig2 = only the part the two do not share).
    """
    return float(np.sqrt(max(0.0, 1.0 - sig2 / var_obs)))


def gap_noise_var(gap_reps):
    """gap_reps: (n_pairs, n_reps) model gaps for fixed pairs, each rep with fresh random numbers. Returns sig2."""
    return float(0.5 * np.mean(np.var(gap_reps, axis=1, ddof=1)))


def calibration(pred, meas):
    """Pearson r, least-squares slope and intercept of measured on predicted, and mean absolute gap."""
    pred, meas = np.asarray(pred), np.asarray(meas)
    r = np.corrcoef(pred, meas)[0, 1]
    slope, icpt = np.polyfit(pred, meas, 1)
    return dict(r=float(r), slope=float(slope), intercept=float(icpt), gap=float(np.mean(np.abs(pred - meas))))
