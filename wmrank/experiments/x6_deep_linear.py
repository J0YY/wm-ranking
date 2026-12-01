"""X6 side experiment (Appendix E): does the R4 reversal bound survive a two-layer linear world model?

Same linear-Gaussian system and data as code/dynamics_toy.py (setup copied, seed 0). The one-layer model W is
replaced by W = W2 W1 with hidden width 16, initialized at scale s0 and trained by full-batch gradient descent on
the same squared loss. Deep linear networks learn modes along sigmoidal curves (Saxe et al., 2014) instead of the
exponential gains 1 - (1 - eta lam)^t, so the exponential-sum argument behind the bound no longer applies.
For 2,000 random policy pairs we count sign changes of the model gap during training and compare them with the
one-layer bound V computed from the same data. Large s0 should approach the one-layer behaviour.

.venv/bin/python -m wmrank.experiments.x6_deep_linear
"""
import numpy as np

n, m, N = 8, 4, 20000
sig2 = np.array([1.0, 0.3, 0.02, 0.005])


def setup(sig2, v=np.array([1.0, 0.6, -1.4, 1.2]), seed=0):
    g = np.random.default_rng(seed)
    A = g.standard_normal((n, n)) / np.sqrt(n)
    c = g.standard_normal(n)
    B = g.standard_normal((n, m))
    B = B * (v / (c @ B))[None, :]
    X = g.standard_normal((n, N))
    Aa = g.standard_normal((m, N)) * np.sqrt(sig2)[:, None]
    Xn = A @ X + B @ Aa + 0.1 * g.standard_normal((n, N))
    return A, B, c, np.vstack([X, Aa]), Xn


A, B, c, Z, Y = setup(sig2)
v = B.T @ c
Sig = Z @ Z.T / N
Cyx = Y @ Z.T / N
W_ls = Cyx @ np.linalg.inv(Sig)
lam, Q = np.linalg.eigh(Sig)
rng = np.random.default_rng(21)
pairs = rng.standard_normal((2000, m))


def linear_bound(db, eta=0.5):
    u = np.concatenate([np.zeros(n), db])
    delta = (c @ W_ls @ Q) * (Q.T @ u)
    rate = -np.log(1 - eta * lam)
    keep = np.abs(delta) > 1e-12
    dk, rk = delta[keep], rate[keep]
    order = np.argsort(-rk)
    s = np.sign(list(-dk[order]) + [dk.sum()])
    s = s[s != 0]
    return max(int(np.sum(s[1:] != s[:-1])) - 1, 0)


bounds = np.array([linear_bound(db) for db in pairs])


def flips(gaps):
    s = np.sign(gaps)
    out = np.zeros(gaps.shape[1], int)
    for j in range(gaps.shape[1]):
        sj = s[:, j][s[:, j] != 0]
        out[j] = np.sum(sj[1:] != sj[:-1])
    return out


def train_deep(s0, eta, steps, hidden=16, seed=0):
    g = np.random.default_rng(seed)
    W1 = s0 * g.standard_normal((hidden, n + m)) / np.sqrt(n + m)
    W2 = s0 * g.standard_normal((n, hidden)) / np.sqrt(hidden)
    rec_t = np.unique(np.round(np.logspace(0, np.log10(steps), 3000)).astype(int))
    rec, k = [], 0
    for t in range(1, steps + 1):
        W = W2 @ W1
        G = W @ Sig - Cyx
        W2, W1 = W2 - eta * G @ W1.T, W1 - eta * W2.T @ G
        if t == rec_t[k]:
            rec.append((W2 @ W1)[:, n:].copy())
            k += 1
            if k == len(rec_t):
                break
    return rec_t[:len(rec)], np.array(rec)


print(f"one-layer bound over 2,000 pairs: mean {bounds.mean():.2f}, max {bounds.max()}")
eta = 0.1 / (np.linalg.svd(W_ls, compute_uv=False)[0] * lam.max())     # stable for the balanced solution
print(f"step size {eta:.2e} (scaled to the largest singular value of W_ls)")
print(" model           pairs flipping   flips > bound V   max flips   E[tau] at end   gain on slowest dim at end")
# one-layer baseline on the same pairs: exact gradient-descent path W(t) = W_ls (I - (I - eta Sig)^t), eta = 0.5
ts1 = np.unique(np.round(np.logspace(0, 7, 4000)).astype(int))
Wa1 = np.array([(W_ls @ Q @ np.diag(1 - (1 - 0.5 * lam) ** t) @ Q.T)[:, n:] for t in ts1])
f1 = flips(np.einsum('i,tia,pa->tp', c, Wa1, pairs))
vh1 = c @ Wa1[-1]
print(f" one layer       {np.mean(f1 > 0):12.1%}   {np.sum(f1 > bounds):10d} ({np.mean(f1 > bounds):.1%})   {f1.max():7d}"
      f"   {np.mean(np.sign(pairs @ v) == np.sign(pairs @ vh1)) * 2 - 1:+.3f}       {vh1[3] / v[3]:.3f}")
for s0, steps in ((1e-3, 1_500_000), (1e-2, 1_500_000), (0.1, 1_500_000), (1.0, 1_500_000)):
    ts, Wa = train_deep(s0, eta, steps)
    gaps = np.einsum('i,tia,pa->tp', c, Wa, pairs)
    f = flips(gaps)
    vh = c @ Wa[-1]
    tau_end = np.mean(np.sign(pairs @ v) == np.sign(pairs @ vh)) * 2 - 1
    print(f" two layer s0={s0:<4g}{np.mean(f > 0):9.1%}   {np.sum(f > bounds):10d} ({np.mean(f > bounds):.1%})"
          f"   {f.max():7d}   {tau_end:+.3f}       {vh[3] / v[3]:.3f}")
    if s0 == 1e-3:
        worst = np.argmax(f - bounds)
        print(f"          worst pair: {f[worst]} flips against a bound of {bounds[worst]}")
