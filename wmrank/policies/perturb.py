"""Perturbation families on the final layer of a SAC actor's mean head (spec Section 4).

phi = [vec(W_mu), b_mu]. The evaluation policy is a = tanh(W latent(obs) + b) with the frozen trunk latent(.).
A family is phi = phi0 + eps * P z with an orthonormal P (D x p) and z ~ N(0, I_p).
"""
import numpy as np
import torch
from stable_baselines3 import SAC


class FinalLayerFamily:
    def __init__(self, ckpt, p=32, basis_seed=0):
        actor = SAC.load(ckpt, device='cpu').actor
        self.trunk = torch.nn.Sequential(actor.features_extractor, actor.latent_pi).eval()
        W, b = actor.mu.weight.detach().double(), actor.mu.bias.detach().double()
        self.act_dim, self.hid = W.shape
        self.phi0 = torch.cat([W.reshape(-1), b]).numpy()
        self.D = self.phi0.size
        rng = np.random.default_rng(basis_seed)
        self.P = np.linalg.qr(rng.standard_normal((self.D, p)))[0]

    @torch.no_grad()
    def latent(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32)
        return self.trunk(x.reshape(-1, x.shape[-1])).double().reshape(*x.shape[:-1], self.hid)

    def act(self, phis, obs, latent=None):
        """phis (B, D), obs (B, N, obs_dim) -> actions (B, N, act_dim) as numpy."""
        phis = torch.as_tensor(phis, dtype=torch.float64)
        lat = self.latent(obs) if latent is None else latent
        W = phis[:, :self.act_dim * self.hid].reshape(-1, self.act_dim, self.hid)
        b = phis[:, self.act_dim * self.hid:]
        return torch.tanh(torch.einsum('bnh,bah->bna', lat, W) + b[:, None]).numpy()

    def sim_act_fn(self, phis):
        """act_fn for Task.returns, evaluating the chunk [c0, c0 + c) of a batch of parameter vectors."""
        return lambda obs, c0, c: self.act(phis[c0:c0 + c], obs)
