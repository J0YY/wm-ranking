"""Follow-ups for derivation A:
  E1b tightness vs. simulation-lemma bound and the relative bound of 2611.01139 (oracle versions)
  E2b matched one-step error, vary only the split common-mode vs contrast-collapse
  E5b allocation fix in the localized-disagreement (checkpoint) regime, incl. mixture rule
"""
import numpy as np
from scipy.stats import kendalltau
from ranking_toy import (make_mdp, policy_eval, occupancy, J, softmax, tv, corrupt,
                         make_policies, S, A, gamma)

rng = np.random.default_rng(1)
P, r, rho0 = make_mdp(rng)
pis = make_policies(P, r, rng)


def residual(P, r, Ph, rh, pi):
    """b^pi = r - rhat + gamma (P - Phat) Vhat^pi  (2611.01139 notation)"""
    Vh, _ = policy_eval(Ph, rh, pi)
    return r - rh + gamma * (P - Ph) @ Vh


def sa_occ(P, pi):
    return occupancy(P, pi, rho0)[:, None] * pi


# ---------------- E1b
Ph, rh = corrupt(P, r, rng, 0.2, 0.3, 0.1)
rows = []
span = lambda X: X.max(1) - X.min(1)
for i in range(len(pis)):
    for j in range(i + 1, len(pis)):
        pi, mu = pis[i], pis[j]
        act = abs((J(Ph, rh, pi, rho0) - J(Ph, rh, mu, rho0)) - (J(P, r, pi, rho0) - J(P, r, mu, rho0)))
        bp, bm = residual(P, r, Ph, rh, pi), residual(P, r, Ph, rh, mu)
        dp, dm = sa_occ(P, pi), sa_occ(P, mu)
        sim = ((dp * np.abs(bp)).sum() + (dm * np.abs(bm)).sum()) / (1 - gamma)
        c = 0.5 * (bp + bm)
        rel = ((dp * np.abs(bp - c)).sum() + (dm * np.abs(bm - c)).sum() + abs(((dp - dm) * c).sum())) / (1 - gamma)
        Vm, Qm = policy_eval(P, r, mu); Vmh, Qmh = policy_eval(Ph, rh, mu)
        d = occupancy(P, pi, rho0); dh = occupancy(Ph, pi, rho0)
        T = tv(pi, mu)
        con = (d @ (T * span(Qmh - Qm)) + np.abs(dh - d) @ (T * span(Qmh))) / (1 - gamma)
        # contrast bound with the exact first term kept (only occupancy term bounded)
        diff = pi - mu
        con_exact1 = (abs(d @ (diff * (Qmh - Qm)).sum(1)) + np.abs(dh - d) @ np.abs((diff * Qmh).sum(1))) / (1 - gamma)
        rows.append((act, sim, rel, con, con_exact1))
rows = np.array(rows)
print("E1b median over pairs (all oracle quantities):")
for name, k in [('actual |gap error|', 0), ('sum of simulation-lemma terms', 1),
                ('relative bound, c=mean residual', 2), ('contrast bound, TV x span', 3),
                ('contrast bound, exact first term', 4)]:
    print(f"   {name:34s} {np.median(rows[:,k]):.4f}")

# ---------------- E2b: matched one-step error
print("E2b matched one-step error, vary split between common-mode and contrast-collapse:")
dbar = np.mean([occupancy(P, p, rho0) for p in pis], 0); pibar = np.mean(pis, 0)
def one_step(Ph):
    return dbar @ (pibar * tv(Ph, P)).sum(1)
target = 0.10
for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
    taus, oss = [], []
    for t in range(30):
        # bisection on overall scale so one-step error == target
        lo, hi = 0.0, 1.0
        seed = rng.integers(1e9)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            g = np.random.default_rng(seed)
            Ph, rh = corrupt(P, r, g, mid * (1 - frac), min(1.0, mid * frac * 3), 0.0)
            if one_step(Ph) < target: lo = mid
            else: hi = mid
        Jh = np.array([J(Ph, rh, p, rho0) for p in pis])
        Jt = np.array([J(P, r, p, rho0) for p in pis])
        taus.append(kendalltau(Jt, Jh)[0]); oss.append(one_step(Ph))
    print(f"   contrast share {frac:.2f}: one-step err {np.mean(oss):.3f}, tau {np.mean(taus):.3f}±{np.std(taus)/np.sqrt(30):.3f}")

# ---------------- E5b: localized disagreement
print("E5b checkpoint regime: policies share a base and differ on ~15% of states")
base = pis[0]
Dset = rng.permutation(S)[: int(0.15 * S)]
loc = []
for k in range(12):
    p = base.copy()
    p[Dset] = softmax(np.log(base[Dset] + 1e-9) + 1.5 * rng.standard_normal((len(Dset), A)), 1.0)
    loc.append(p)
Jt = np.array([J(P, r, p, rho0) for p in loc])
dbar = np.mean([occupancy(P, p, rho0) for p in loc], 0); pibar = np.mean(loc, 0)
dis = np.mean([tv(loc[i], loc[j]) for i in range(12) for j in range(i + 1, 12)], 0)
print(f"   fraction of states with disagreement>0.01: {(dis>0.01).mean():.2f}; true J sd {Jt.std():.4f}")

def fit(w, n, g):
    w = w.ravel() / w.sum()
    idx = g.choice(S * A, size=n, p=w)
    counts = np.zeros((S, A, S))
    for k in idx:
        s, a = divmod(k, A)
        counts[s, a, g.choice(S, p=P[s, a])] += 1
    return (counts + 0.05) / (counts + 0.05).sum(-1, keepdims=True)

onpol = dbar[:, None] * pibar
disag = (dbar * dis)[:, None] * np.ones((S, A))
allocs = {
    'on-policy': onpol,
    'disagreement-only, uniform a': disag,
    'mixture 50/50 (derived)': 0.5 * onpol / onpol.sum() + 0.5 * disag / disag.sum(),
}
for n in [1000, 4000]:
    out = {}
    for k, w in allocs.items():
        ts = []
        for t in range(30):
            g = np.random.default_rng(1000 * t + n)
            Ph = fit(w, n, g)
            ts.append(kendalltau(Jt, [J(Ph, r, p, rho0) for p in loc])[0])
        out[k] = (np.mean(ts), np.std(ts) / np.sqrt(30))
    print(f"   n={n}: " + "; ".join(f"{k}: {m:.3f}±{s:.3f}" for k, (m, s) in out.items()))
