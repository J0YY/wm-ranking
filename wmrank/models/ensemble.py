"""Probabilistic MLP ensemble world model (spec Section 4) and batched model rollouts with common random numbers.

Each member predicts a diagonal Gaussian over [delta_obs, reward] and, for tasks with termination, a termination
logit. Inputs and targets are standardized with statistics of the training data. Training saves snapshots on a
schedule so that X6 can follow rankings through training.
"""
import numpy as np
import torch
import torch.nn as nn


class EnsembleLinear(nn.Module):
    def __init__(self, E, i, o):
        super().__init__()
        self.w = nn.Parameter(torch.randn(E, i, o) / np.sqrt(i))
        self.b = nn.Parameter(torch.zeros(E, 1, o))

    def forward(self, x):          # x (E, B, i)
        return torch.baddbmm(self.b, x, self.w)


class Ensemble(nn.Module):
    def __init__(self, obs_dim, act_dim, E=5, hidden=200, layers=4, term=False):
        super().__init__()
        self.obs_dim, self.act_dim, self.E, self.term = obs_dim, act_dim, E, term
        dims = [obs_dim + act_dim] + [hidden] * layers
        self.body = nn.ModuleList(EnsembleLinear(E, a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out_dim = obs_dim + 1
        self.head = EnsembleLinear(E, hidden, 2 * self.out_dim + int(term))
        self.max_logvar = nn.Parameter(0.5 * torch.ones(1, 1, self.out_dim))
        self.min_logvar = nn.Parameter(-10 * torch.ones(1, 1, self.out_dim))
        for k, d in (('in_mu', obs_dim + act_dim), ('in_sd', obs_dim + act_dim), ('out_mu', self.out_dim), ('out_sd', self.out_dim)):
            self.register_buffer(k, torch.zeros(d))

    def set_norm(self, X, Y):
        self.in_mu, self.in_sd = X.mean(0), X.std(0) + 1e-6
        self.out_mu, self.out_sd = Y.mean(0), Y.std(0) + 1e-6

    def forward(self, x):          # x (E, B, obs+act), raw units -> normalized mean, logvar, term logit
        h = (x - self.in_mu) / self.in_sd
        for l in self.body:
            h = torch.nn.functional.silu(l(h))
        o = self.head(h)
        mean, logvar = o[..., :self.out_dim], o[..., self.out_dim:2 * self.out_dim]
        logvar = self.max_logvar - nn.functional.softplus(self.max_logvar - logvar)
        logvar = self.min_logvar + nn.functional.softplus(logvar - self.min_logvar)
        tl = o[..., -1] if self.term else None
        return mean, logvar, tl

    def loss(self, x, y, done=None):
        mean, logvar, tl = self(x)
        yn = (y - self.out_mu) / self.out_sd
        nll = (((mean - yn) ** 2) * torch.exp(-logvar) + logvar).mean()
        reg = 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
        out = nll + reg
        if self.term:
            out = out + nn.functional.binary_cross_entropy_with_logits(tl, done)
        return out

    @torch.no_grad()
    def mse(self, x, y):
        """Mean squared error of the members' mean predictions in raw units, averaged over members."""
        x = x.float()
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.E, -1, -1)
        mean, _, _ = self(x)
        return float((((mean * self.out_sd + self.out_mu) - y) ** 2).mean())


def train(model, data, steps, batch=256, lr=1e-3, wd=1e-5, snapshots=(), device='cpu', seed=0, log=None):
    """data: dict of float32 arrays obs, act, rew, next_obs, done. Each member sees its own bootstrap order.
    Returns {step: state_dict} for the requested snapshot steps (always including the final step)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(np.concatenate([data['obs'], data['act']], 1), dtype=torch.float32)
    Y = torch.as_tensor(np.concatenate([data['next_obs'] - data['obs'], data['rew'][:, None]], 1), dtype=torch.float32)
    Dn = torch.as_tensor(data['done'], dtype=torch.float32)
    model.set_norm(X, Y)
    model.to(device)
    X, Y, Dn = X.to(device), Y.to(device), Dn.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = X.shape[0]
    snaps, want = {}, set(snapshots) | {steps}
    for t in range(1, steps + 1):
        idx = torch.randint(0, n, (model.E, batch), generator=g).to(device)
        loss = model.loss(X[idx], Y[idx], Dn[idx] if model.term else None)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t in want:
            snaps[t] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if log and t % 5000 == 0:
            log(f'  step {t} loss {loss.item():.4f}')
    model.to('cpu')
    return snaps


@torch.no_grad()
def model_returns(model, family, phis, init_obs, H, seed, crn=True, n_rep=1, chunk=64, mean_only=False,
                  act_transform=None, reward_transform=None, obs_bounds=None):
    """Mean H-step model return of each policy, starting from the fixed initial observations.

    At every step each trajectory uses one ensemble member and one Gaussian draw. With crn=True these random
    numbers depend only on (initial state, repetition, step), so all policies share them. Termination enters as a
    survival weight on reward instead of a sampled event. act_transform(obs, a) and reward_transform(obs, r) are
    optional corruptions applied inside the model only (for example shrinking the effect of some action dims).
    obs_bounds=(lo, hi) clamps predicted observations to a box, usually the training data's range widened by a
    margin, which stops rollouts that leave the data from diverging.
    """
    obs0 = torch.as_tensor(np.repeat(init_obs, n_rep, 0), dtype=torch.float32)
    N = obs0.shape[0]
    out = []
    for c0 in range(0, len(phis), chunk):
        ph = phis[c0:c0 + chunk]
        B = len(ph)
        gen = torch.Generator().manual_seed(int(seed))
        obs = obs0.expand(B, N, -1).clone()
        ret = torch.zeros(B, N, dtype=torch.float64)
        surv = torch.ones(B, N, dtype=torch.float64)
        for _ in range(H):
            a = torch.as_tensor(family.act(ph, obs.numpy()), dtype=torch.float32)
            if act_transform is not None:
                a = act_transform(obs, a)
            x = torch.cat([obs, a], -1).reshape(1, B * N, -1).expand(model.E, -1, -1)
            mean, logvar, tl = model(x)
            shape = (1, N) if crn else (B, N)
            mem = torch.randint(0, model.E, shape, generator=gen).expand(B, N).reshape(-1)
            noise = torch.randn(*shape, model.out_dim, generator=gen).expand(B, N, -1).reshape(B * N, -1)
            ar = torch.arange(B * N)
            mu_, lv = mean[mem, ar], logvar[mem, ar]
            yn = mu_ if mean_only else mu_ + torch.exp(0.5 * lv) * noise
            y = (yn * model.out_sd + model.out_mu).reshape(B, N, -1)
            r = y[..., -1] if reward_transform is None else reward_transform(obs, y[..., -1])
            ret += surv * r.double()
            obs = obs + y[..., :-1]
            if obs_bounds is not None:
                obs = torch.maximum(torch.minimum(obs, obs_bounds[1]), obs_bounds[0])
            if model.term:      # expected return over termination, which keeps the score smooth in phi
                surv = surv * (1 - torch.sigmoid(tl[mem, ar]).reshape(B, N).double())
        out.append(ret.mean(1).numpy())
    return np.concatenate(out)
