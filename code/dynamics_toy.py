"""
Derivation F: how a world model's policy rankings evolve during training.

Linear-Gaussian one-step control: x ~ N(0, I_n), x' = A x + B a + w, reward c'x'.
Policies differ by a mean action offset b (a = b + shared feedback), so J(pi) - J(mu) = c'B (b_pi - b_mu).
World model W = [A_hat B_hat] trained by full-batch gradient descent on squared error from W(0) = 0.
Data actions a ~ N(0, diag(sig2)): some action directions are barely excited by the data.

Theory:
  F1  W(t) = W_ls (I - (I - eta Sigma)^t): each input eigen-direction k is learned with its own gain
      kappa_k(t) = 1 - (1 - eta lam_k)^t; weakly excited action directions are learned last.
  F2  for any pair, the model gap is an exponential sum f(t) = sum_k delta_k kappa_k(t); by the
      Laguerre-Descartes rule its number of sign changes for t > 0 is at most
      (sign changes in the coefficient sequence ordered by rate) - 1.
  F3  two-speed case: the pair is misranked until t* ~ ln(delta_slow / Delta) / (-ln(1 - eta lam_slow)).
  F4  combined with the arcsin law: E[tau(t)] = (2/pi) arcsin(cos(B_hat(t)'c, B'c)) for isotropic offsets.
  F5  more action noise in slow directions shortens the misranking period in proportion to 1/lam_slow.
  F6  validation loss can sit within a small fraction of its floor while rankings are still wrong.
"""
import numpy as np
from scipy.stats import kendalltau

rng = np.random.default_rng(11)
n, m, N, eta = 8, 4, 20000, 0.5


def setup(sig2, v=np.array([1.0, 0.6, -1.4, 1.2]), seed=0):
    g = np.random.default_rng(seed)
    A = g.standard_normal((n, n)) / np.sqrt(n)
    c = g.standard_normal(n)
    B = g.standard_normal((n, m))
    B = B * (v / (c @ B))[None, :]            # action gradient B'c equals v exactly
    X = g.standard_normal((n, N))
    Aa = g.standard_normal((m, N)) * np.sqrt(sig2)[:, None]
    Xn = A @ X + B @ Aa + 0.1 * g.standard_normal((n, N))
    Z = np.vstack([X, Aa])
    return A, B, c, Z, Xn


def train_path(Z, Y, steps_grid):
    """exact GD iterates W(t) = W_ls (I - (I - eta Sig)^t) via eigendecomposition"""
    Sig = Z @ Z.T / Z.shape[1]
    W_ls = (Y @ Z.T / Z.shape[1]) @ np.linalg.inv(Sig)
    lam, Q = np.linalg.eigh(Sig)
    out = []
    for t in steps_grid:
        G = Q @ np.diag(1 - (1 - eta * lam) ** t) @ Q.T
        out.append(W_ls @ G)
    return out, W_ls, lam, Q, Sig


def loss(W, Z, Y):
    return np.mean((W @ Z - Y) ** 2)


steps = np.unique(np.round(np.logspace(0, 6, 140)).astype(int))
sig2 = np.array([1.0, 0.3, 0.02, 0.005])
A, B, c, Z, Y = setup(sig2)
v = B.T @ c
Ws, W_ls, lam, Q, Sig = train_path(Z, Y, steps)
b = rng.standard_normal((40, m))                       # 40 candidate policies (action offsets)
Jt = b @ v

print("F1  learned action gain per action dimension at selected steps (theory: 1-(1-eta*sig2)^t)")
for t_show in (10, 100, 1000, 10000, 100000):
    i = np.searchsorted(steps, t_show)
    Bh = Ws[i][:, n:]
    gains = (c @ Bh) / v
    theo = 1 - (1 - eta * sig2) ** steps[i]
    print(f"   t={steps[i]:>6d}: measured {np.round(gains, 3)}  theory {np.round(theo, 3)}")

print("\nF4  Kendall tau over training: measured on 40 policies vs arcsin prediction")
floor = loss(W_ls, Z, Y)
L0 = loss(np.zeros_like(W_ls), Z, Y)
rec = []
for i, t in enumerate(steps):
    Bh = Ws[i][:, n:]
    vh = c @ Bh
    tau = kendalltau(Jt, b @ vh)[0]
    pred = 2 / np.pi * np.arcsin(vh @ v / np.linalg.norm(vh) / np.linalg.norm(v)) if np.linalg.norm(vh) > 0 else 0
    excess = (loss(Ws[i], Z, Y) - floor) / (L0 - floor)
    rec.append((t, tau, pred, excess))
rec = np.array(rec)
for t_show in (3, 30, 300, 3000, 30000, 300000):
    i = np.searchsorted(rec[:, 0], t_show)
    print(f"   t={int(rec[i,0]):>6d}: tau {rec[i,1]:+.3f}  arcsin prediction {rec[i,2]:+.3f}  excess loss {rec[i,3]:.4f}")
first_good_loss = rec[np.argmax(rec[:, 3] < 0.01), 0]
first_good_tau = rec[np.argmax(rec[:, 1] > 0.9), 0]
print(f"F6  excess validation loss falls below 1% at t={int(first_good_loss)}; tau first exceeds 0.9 at t={int(first_good_tau)}")
i = np.searchsorted(rec[:, 0], first_good_loss)
print(f"    tau at the step where loss looks converged: {rec[i,1]:+.3f}")

print("\nF2  reversal bound over 2,000 random policy pairs")
# coefficients in the eigenbasis of the full input covariance
fine = np.unique(np.round(np.logspace(0, 7, 4000)).astype(int))
viol = 0; with_rev = 0; counts = []
for _ in range(2000):
    db = rng.standard_normal(m)
    u = np.concatenate([np.zeros(n), db])
    delta = (c @ W_ls @ Q) * (Q.T @ u)                 # per-eigendirection contribution to the true gap
    rate = -np.log(1 - eta * lam)
    keep = np.abs(delta) > 1e-12
    dk, rk = delta[keep], rate[keep]
    order = np.argsort(-rk)                            # exponents -rate ascending
    coeffs = list(-dk[order]) + [dk.sum()]
    s = np.sign(coeffs); s = s[s != 0]
    bound = max(int(np.sum(s[1:] != s[:-1])) - 1, 0)
    f = np.array([np.sum(dk * (1 - np.exp(-rk * t))) for t in fine])
    sg = np.sign(f); sg = sg[sg != 0]
    rev = int(np.sum(sg[1:] != sg[:-1]))
    counts.append((rev, bound)); viol += rev > bound; with_rev += rev > 0
counts = np.array(counts)
print(f"   pairs with at least one reversal during training: {with_rev}/2000; bound violated: {viol}")
print(f"   max reversals observed {counts[:,0].max()}, max bound {counts[:,1].max()}")

print("\nF3/F5  time until a two-speed pair is ranked correctly, and the effect of more action noise")
db = np.array([-0.4, 0.0, 0.0, 1.0])                   # policy loses on a fast direction, wins on a slow one
delta_fast, delta_slow = v[0] * db[0], v[3] * db[3]
Delta = delta_fast + delta_slow
print(f"   pair: fast contribution {delta_fast:+.2f}, slow contribution {delta_slow:+.2f}, true gap {Delta:+.2f}")
for s_slow in (0.005, 0.02, 0.08):
    sg2 = sig2.copy(); sg2[3] = s_slow
    A_, B_, c_, Z_, Y_ = setup(sg2)
    Ws_, W_ls_, lam_, Q_, _ = train_path(Z_, Y_, fine)
    gap = np.array([c_ @ W[:, n:] @ db for W in Ws_])
    wrong = np.where(np.sign(gap) != np.sign(Delta))[0]
    t_obs = fine[wrong[-1] + 1] if len(wrong) else 0
    t_pred = np.log(delta_slow / Delta) / (-np.log(1 - eta * s_slow))
    print(f"   slow-direction data variance {s_slow:.3f}: misranked until t={t_obs:>7d}; predicted {t_pred:9.0f}")
