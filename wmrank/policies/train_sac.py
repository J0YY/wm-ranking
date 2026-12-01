"""SAC run that saves evenly spaced checkpoints for the MuJoCo testbed (spec Section 4).

.venv/bin/python -m wmrank.policies.train_sac --env HalfCheetah-v5 --steps 1000000 --n_ckpt 50 --seed 0
Checkpoints go to runs/sac/<env>_s<seed>/ckpt_<step>.zip, with a progress CSV of deterministic evaluation returns.
"""
import argparse
import csv
import os
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback


class Checkpointer(BaseCallback):
    def __init__(self, every, out, eval_env, n_eval=5):
        super().__init__()
        self.every, self.out, self.eval_env, self.n_eval = every, out, eval_env, n_eval
        self.t0 = time.time()
        self.log = open(os.path.join(out, 'progress.csv'), 'a', newline='')
        self.w = csv.writer(self.log)

    def _evaluate(self):
        rets = []
        for i in range(self.n_eval):
            obs, _ = self.eval_env.reset(seed=10_000 + i)
            done, ret = False, 0.0
            while not done:
                a, _ = self.model.predict(obs, deterministic=True)
                obs, r, term, trunc, _ = self.eval_env.step(a)
                ret += r
                done = term or trunc
            rets.append(ret)
        return float(np.mean(rets))

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            self.model.save(os.path.join(self.out, f'ckpt_{self.num_timesteps:07d}'))
            ret = self._evaluate()
            self.w.writerow([self.num_timesteps, ret, round(time.time() - self.t0)])
            self.log.flush()
            print(f'{self.num_timesteps} eval_return {ret:.1f} elapsed {time.time() - self.t0:.0f}s', flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default='HalfCheetah-v5')
    ap.add_argument('--steps', type=int, default=1_000_000)
    ap.add_argument('--n_ckpt', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', default='runs/sac')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = os.path.join(a.out, f'{a.env}_s{a.seed}')
    os.makedirs(out, exist_ok=True)
    env, eval_env = gym.make(a.env), gym.make(a.env)
    model = SAC('MlpPolicy', env, seed=a.seed, device='cpu', verbose=0)
    model.learn(a.steps, callback=Checkpointer(a.steps // a.n_ckpt, out, eval_env))
    model.save(os.path.join(out, 'final'))


if __name__ == '__main__':
    main()
