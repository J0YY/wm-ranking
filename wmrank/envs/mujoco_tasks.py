"""MuJoCo task wrappers for testbed T1: fixed initial-state sets and batched closed-loop rollouts.

The true score of a policy is its undiscounted H-step return averaged over a fixed set of initial states. MuJoCo
and the deterministic evaluation policy make that score noise-free, provided each rollout starts from fully reset
simulator data: environments are reused across calls, and set_state alone keeps the previous episode's solver
warm-start, which the chaotic dynamics amplify into return differences of the order of the family's score spread
(found 30 November; the X1 pilot of 29 November ran without the reset). On Hopper and Walker2d an episode that
terminates stops accumulating reward.
"""
import numpy as np
import gymnasium as gym
import mujoco


class Task:
    def __init__(self, name, n_init=50, H=300, init_seed=0, max_envs=3200):
        self.name, self.H = name, H
        self._envs = []
        self.max_envs = max_envs
        probe = gym.make(name).unwrapped
        self.obs_dim = probe.observation_space.shape[0]
        self.act_dim = probe.action_space.shape[0]
        self.init = []
        for i in range(n_init):
            probe.reset(seed=init_seed + i)
            self.init.append((probe.data.qpos.copy(), probe.data.qvel.copy()))

    def envs(self, k):
        while len(self._envs) < k:
            e = gym.make(self.name).unwrapped
            e.reset(seed=0)
            self._envs.append(e)
        return self._envs[:k]

    def returns(self, act_fn, n_pol, H=None):
        """Returns (n_pol,) mean H-step returns over the fixed initial states.

        act_fn(obs) maps an (n_pol, n_init, obs_dim) array to (n_pol, n_init, act_dim) actions.
        """
        H = H or self.H
        N = len(self.init)
        chunk = max(1, self.max_envs // N)
        out = []
        for c0 in range(0, n_pol, chunk):
            c = min(chunk, n_pol - c0)
            envs = self.envs(c * N)
            obs = np.zeros((c, N, self.obs_dim))
            for j, e in enumerate(envs):
                qp, qv = self.init[j % N]
                mujoco.mj_resetData(e.model, e.data)
                e.set_state(qp, qv)
                obs[j // N, j % N] = e._get_obs()
            ret = np.zeros((c, N))
            alive = np.ones((c, N), bool)
            for _ in range(H):
                act = act_fn(obs, c0, c)
                for j, e in enumerate(envs):
                    b, i = divmod(j, N)
                    if not alive[b, i]:
                        continue
                    o, r, term, _, _ = e.step(act[b, i])
                    obs[b, i] = o
                    ret[b, i] += r
                    if term:
                        alive[b, i] = False
            out.append(ret.mean(1))
        return np.concatenate(out)
