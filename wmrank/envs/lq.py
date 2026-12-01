"""Linear-quadratic testbed with closed-form expected returns, used to validate the estimators (X0).

Dynamics x' = A x + B u + sigma_w w with w ~ N(0, I). Reward -(x - x*)' Q (x - x*) - u' R u. Linear policies
u = K x + k with parameters phi = [vec(K), k]. Undiscounted return over horizon H, averaged over a fixed set of
initial states. The real system has sigma_w = 0, so its score on the fixed set is deterministic. A world model is
another LQ instance, usually with sigma_w > 0, standing in for a probabilistic ensemble that is sampled.
"""
import numpy as np
import torch

DT = torch.float64


def _t(x):
    return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=DT)


class LQ:
    def __init__(self, A, B, Q, R, xstar, sigma_w=0.0, H=300):
        self.A, self.B, self.Q, self.R, self.xstar = (_t(v) for v in (A, B, Q, R, xstar))
        self.sigma_w, self.H = float(sigma_w), int(H)
        self.n, self.m = self.B.shape
        self.D = self.m * self.n + self.m

    def unpack(self, phi):
        mn = self.m * self.n
        return phi[..., :mn].reshape(*phi.shape[:-1], self.m, self.n), phi[..., mn:]

    def expected_return(self, phi, X0):
        """Exact expected return, (P, D) -> (P,), differentiable in phi. Mean and covariance are propagated."""
        phi = _t(phi)
        one = phi.dim() == 1
        phi = phi[None] if one else phi
        K, k = self.unpack(phi)
        Kt = K.transpose(-1, -2)
        AK = self.A + self.B @ K
        bk = k @ self.B.T
        QK = self.Q + Kt @ self.R @ K
        m = _t(X0).expand(phi.shape[0], -1, -1)
        C = torch.zeros(phi.shape[0], self.n, self.n, dtype=DT)
        I = torch.eye(self.n, dtype=DT)
        s2 = self.sigma_w ** 2
        total = torch.zeros(phi.shape[0], dtype=DT)
        for _ in range(self.H):
            u = m @ Kt + k[:, None, :]
            d = m - self.xstar
            c = ((d @ self.Q) * d).sum(-1) + ((u @ self.R) * u).sum(-1)
            total = total + c.mean(-1) + (QK * C).sum((-1, -2))
            m = m @ AK.transpose(-1, -2) + bk[:, None, :]
            if s2:
                C = AK @ C @ AK.transpose(-1, -2) + s2 * I
        out = -total
        return out[0] if one else out

    def grad(self, phi, X0):
        """Exact gradient of the expected return at one policy, (D,) -> (D,)."""
        phi = _t(phi).clone().requires_grad_(True)
        self.expected_return(phi, X0).backward()
        return phi.grad.detach().numpy()

    @torch.no_grad()
    def sample_return(self, phi, X0, seed, crn=True, n_rep=1):
        """Monte Carlo return of each policy in a batch, (P, D) -> (P,).

        crn=True draws one noise sequence per (initial state, repetition) and shares it across all policies in the
        batch (common random numbers). crn=False draws fresh noise for each policy.
        """
        phi = _t(phi)
        P = phi.shape[0]
        X0 = _t(X0).repeat(n_rep, 1)
        N = X0.shape[0]
        K, k = self.unpack(phi)
        Kt = K.transpose(-1, -2)
        AKt = (self.A + self.B @ K).transpose(-1, -2)
        bk = (k @ self.B.T)[:, None, :]
        gen = torch.Generator().manual_seed(int(seed))
        x = X0.expand(P, -1, -1).clone()
        total = torch.zeros(P, dtype=DT)
        for _ in range(self.H):
            u = x @ Kt + k[:, None, :]
            d = x - self.xstar
            total -= (((d @ self.Q) * d).sum(-1) + ((u @ self.R) * u).sum(-1)).mean(-1)
            x = x @ AKt + bk
            if self.sigma_w:
                shape = (1, N, self.n) if crn else (P, N, self.n)
                x = x + self.sigma_w * torch.randn(shape, generator=gen, dtype=DT)
        return total.numpy()


def make_system(rng, n=12, m=4, radius=0.97, H=300, target_scale=1.0):
    """Random stable-ish open-loop system, its LQR gain, and a fixed initial-state set."""
    from scipy.linalg import solve_discrete_are
    A = rng.standard_normal((n, n))
    A = radius * A / np.max(np.abs(np.linalg.eigvals(A)))
    B = rng.standard_normal((n, m)) / np.sqrt(n)
    Q, R = np.eye(n), 0.1 * np.eye(m)
    xstar = target_scale * rng.standard_normal(n) / np.sqrt(n)
    Pr = solve_discrete_are(A, B, Q, R)
    K_lqr = -np.linalg.solve(R + B.T @ Pr @ B, B.T @ Pr @ A)
    return dict(A=A, B=B, Q=Q, R=R, xstar=xstar, K_lqr=K_lqr, H=H)
