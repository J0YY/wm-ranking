"""Collect world-model training data from the real MuJoCo task under different behaviour sources (spec Section 4).

behaviour(obs_batch) -> actions in [-1, 1]; Gaussian action noise with per-dimension sd (scalar or vector) is
added and clipped, which covers the isotropic, matched and square-root designs of X7.
"""
import numpy as np
import gymnasium as gym


def collect(name, behaviour, n_steps, seed=0, noise_sd=0.0, n_envs=16, ep_len=300):
    rng = np.random.default_rng(seed)
    envs = [gym.make(name).unwrapped for _ in range(n_envs)]
    obs = np.stack([e.reset(seed=seed * 1000 + i)[0] for i, e in enumerate(envs)])
    t = np.zeros(n_envs, int)
    buf = {k: [] for k in ('obs', 'act', 'rew', 'next_obs', 'done')}
    n_resets = n_envs
    while len(buf['obs']) * n_envs < n_steps:
        a = np.asarray(behaviour(obs), dtype=float)
        a = np.clip(a + rng.standard_normal(a.shape) * noise_sd, -1, 1)
        rows = [e.step(a[i]) for i, e in enumerate(envs)]
        nxt = np.stack([r[0] for r in rows])
        term = np.array([r[2] for r in rows])
        for k, v in zip(buf, (obs, a, np.array([r[1] for r in rows]), nxt, term)):
            buf[k].append(v.copy())
        t += 1
        obs = nxt
        for i in np.where(term | (t >= ep_len))[0]:
            obs[i] = envs[i].reset(seed=seed * 1000 + n_resets)[0]
            n_resets += 1
            t[i] = 0
    return {k: np.concatenate(v)[:n_steps].astype(np.float32) for k, v in buf.items()}


def uniform_behaviour(act_dim, seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs: rng.uniform(-1, 1, (len(obs), act_dim))


def family_behaviour(family, phi):
    """Deterministic action of one policy from a FinalLayerFamily, used as a behaviour source."""
    ph = np.asarray(phi)[None]
    return lambda obs: family.act(ph, obs[None])[0]
