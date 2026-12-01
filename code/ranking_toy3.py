"""E2c: which diagnostic predicts ranking fidelity?
Scale-free value-contrast ALIGNMENT should predict exact-evaluation tau (flips);
value-contrast GAIN should predict the extra cost under finite Monte Carlo evaluation.
"""
import numpy as np
from scipy.stats import kendalltau, spearmanr
from ranking_toy import (make_mdp, policy_eval, occupancy, J, softmax, tv, corrupt,
                         make_policies, S, A, gamma)

rng = np.random.default_rng(2)
P, r, rho0 = make_mdp(rng)
broad = make_policies(P, r, rng)
base = broad[0]
Dset = rng.permutation(S)[: int(0.15 * S)]
loc = []
for k in range(12):
    p = base.copy()
    p[Dset] = softmax(np.log(base[Dset] + 1e-9) + 1.5 * rng.standard_normal((len(Dset), A)), 1.0)
    loc.append(p)


def diag(Ph, rh, pis, ref):
    dbar = np.mean([occupancy(P, p, rho0) for p in pis], 0)
    pibar = np.mean(pis, 0)
    dis = np.mean([tv(pis[i], pis[j]) for i in range(len(pis)) for j in range(i + 1, len(pis))], 0)
    one = dbar @ (pibar * tv(Ph, P)).sum(1)
    Jt = np.array([J(P, r, p, rho0) for p in pis]); Jh = np.array([J(Ph, rh, p, rho0) for p in pis])
    absr = np.mean(np.abs(Jh - Jt))
    con1 = 0.0
    for a in range(A):
        for b in range(a + 1, A):
            con1 += dbar @ (0.5 * np.abs((Ph[:, a] - Ph[:, b]) - (P[:, a] - P[:, b])).sum(1))
    # value-level contrasts of the reference policy, centered per state, weighted by d_bar * disagreement
    _, Q = policy_eval(P, r, ref); _, Qh = policy_eval(Ph, rh, ref)
    C = Q - Q.mean(1, keepdims=True); Ch = Qh - Qh.mean(1, keepdims=True)
    w = (dbar * dis)[:, None] * np.ones((S, A)); w = w / w.sum()
    align = (w * C * Ch).sum() / np.sqrt((w * C * C).sum() * (w * Ch * Ch).sum())
    gain = (w * C * Ch).sum() / (w * C * C).sum()
    tau_exact = kendalltau(Jt, Jh)[0]
    sd = np.std(Jt)
    noisy = np.mean([kendalltau(Jt, Jh + 0.5 * sd * rng.standard_normal(len(Jh)))[0] for _ in range(100)])
    return one, absr, con1, align, gain, tau_exact, noisy


for name, pis in [('broad policies', broad), ('checkpoint regime (localized)', loc)]:
    rows = []
    for _ in range(400):
        ac, ak, ar = rng.uniform(0, 0.5), rng.uniform(0, 0.95), rng.uniform(0, 0.3)
        Ph, rh = corrupt(P, r, rng, ac, ak, ar)
        rows.append(diag(Ph, rh, pis, pis[0]))
    one, absr, con1, align, gain, te, tn = np.array(rows).T
    print(f"{name}: Spearman correlation with tau")
    print(f"   {'diagnostic':38s} exact-eval tau   noisy-eval tau")
    for lab, x in [('one-step prediction error', one), ('per-policy |J-Jhat|', absr),
                   ('one-step contrast error', con1), ('value-contrast alignment (scale-free)', align),
                   ('value-contrast gain kappa', gain)]:
        print(f"   {lab:38s} {spearmanr(x, te)[0]:+.3f}           {spearmanr(x, tn)[0]:+.3f}")
