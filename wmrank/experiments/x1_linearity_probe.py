"""X1 settings probe: how the linear share of the true score depends on eps, the number of initial states and H.

At the X1 pilot's chosen eps = 0.1 only about half of the true score variance across the family is linear in the
perturbation, which caps measured tau near (2/pi) arcsin sqrt(0.48) = 0.49. Roughness that is independent across
initial states averages out as their number grows, and chaotic divergence grows with the horizon, so both are
candidates for raising the share. Uses the same base checkpoint and subspace as wmrank/configs/x1_halfcheetah.json.

.venv/bin/python -u -m wmrank.experiments.x1_linearity_probe
"""
import time

import numpy as np
import torch

from wmrank.envs.mujoco_tasks import Task
from wmrank.policies.perturb import FinalLayerFamily
from wmrank.grads.estimators import regression_grad_halves, cosine

torch.set_num_threads(2)
fam = FinalLayerFamily('runs/sac/HalfCheetah-v5_s0/ckpt_0100000.zip', 32, 0)
rng = np.random.default_rng(1)
t0 = time.time()
M = 128
settings = [(50, 300, 0.15), (50, 300, 0.2), (50, 100, 0.1), (50, 100, 0.2), (50, 100, 0.3),
            (200, 300, 0.1), (200, 300, 0.15)]
print(f"HalfCheetah-v5 base ckpt_0100000, p=32, {M} antithetic pairs per setting, least-squares halves")
for n_init, H, eps in settings:
    task = Task('HalfCheetah-v5', n_init, H)
    f = lambda phis: task.returns(fam.sim_act_fn(np.asarray(phis)), len(phis))
    ga, gb, s = regression_grad_halves(f, fam.phi0, fam.P, eps, M, rng)
    share = eps ** 2 * (ga @ gb) / np.var(s)
    print(f"   n_init={n_init:3d} H={H:3d} eps={eps:<5g} score sd {np.std(s):7.2f}  linear share {share:+.3f}  "
          f"cosine of halves {cosine(ga, gb):+.3f}  [{time.time() - t0:.0f}s]", flush=True)
