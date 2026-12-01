"""Robustness of derivation A across random MDPs, plus an honest Monte Carlo test of the 1/kappa^2 claim.
R1 diagnostic correlations (E2c) over 5 MDP seeds
R2 one-directional flips under state-dependent attenuation (E4) over 5 seeds
R3 disagreement-targeted allocation vs on-policy (E5b) over 5 seeds
R4 MC evaluation inside the model: does attenuation also shrink the model's return sd? (if so, no 1/kappa^2 penalty)
"""
import numpy as np
from scipy.stats import kendalltau, spearmanr
import ranking_toy as rt
from ranking_toy import policy_eval, occupancy, J, softmax, tv, corrupt, S, A, gamma


def localized_policies(P, r, rng, base_pis):
    base = base_pis[0]
    Dset = rng.permutation(S)[: int(0.15 * S)]
    loc = []
    for k in range(12):
        p = base.copy()
        p[Dset] = softmax(np.log(base[Dset] + 1e-9) + 1.5 * rng.standard_normal((len(Dset), A)), 1.0)
        loc.append(p)
    return loc


def diag(P, r, rho0, Ph, rh, pis, rng):
    dbar = np.mean([occupancy(P, p, rho0) for p in pis], 0); pibar = np.mean(pis, 0)
    dis = np.mean([tv(pis[i], pis[j]) for i in range(len(pis)) for j in range(i + 1, len(pis))], 0)
    one = dbar @ (pibar * tv(Ph, P)).sum(1)
    Jt = np.array([J(P, r, p, rho0) for p in pis]); Jh = np.array([J(Ph, rh, p, rho0) for p in pis])
    absr = np.mean(np.abs(Jh - Jt))
    _, Q = policy_eval(P, r, pis[0]); _, Qh = policy_eval(Ph, rh, pis[0])
    C = Q - Q.mean(1, keepdims=True); Ch = Qh - Qh.mean(1, keepdims=True)
    w = (dbar * dis)[:, None] * np.ones((S, A)); w /= w.sum()
    align = (w * C * Ch).sum() / np.sqrt((w * C * C).sum() * (w * Ch * Ch).sum())
    gain = (w * C * Ch).sum() / (w * C * C).sum()
    te = kendalltau(Jt, Jh)[0]
    sd = np.std(Jt)
    tn = np.mean([kendalltau(Jt, Jh + 0.5 * sd * rng.standard_normal(len(Jh)))[0] for _ in range(60)])
    return one, absr, align, gain, te, tn


R1 = {k: [] for k in ['broad', 'local']}
R2, R3 = [], []
for seed in range(5):
    rng = np.random.default_rng(10 + seed)
    P, r, rho0 = rt.make_mdp(rng)
    broad = rt.make_policies(P, r, rng)
    loc = localized_policies(P, r, rng, broad)
    for name, pis in [('broad', broad), ('local', loc)]:
        rows = []
        for _ in range(200):
            Ph, rh = corrupt(P, r, rng, rng.uniform(0, .5), rng.uniform(0, .95), rng.uniform(0, .3))
            rows.append(diag(P, r, rho0, Ph, rh, pis, rng))
        one, absr, align, gain, te, tn = np.array(rows).T
        R1[name].append([spearmanr(one, te)[0], spearmanr(absr, te)[0], spearmanr(align, te)[0], spearmanr(gain, te)[0],
                         spearmanr(one, tn)[0], spearmanr(absr, tn)[0], spearmanr(align, tn)[0], spearmanr(gain, tn)[0]])
    # R2
    Vs = np.zeros(S)
    for _ in range(500):
        Qs = r + gamma * P @ Vs; Vs = Qs.max(1)
    greedy = np.eye(A)[Qs.argmax(1)]
    Lmask = np.zeros(S); Lmask[rng.permutation(S)[: S // 2]] = 1
    base = broad[0]
    def improve(m, s):
        p = base.copy(); p[m > 0] = (1 - s) * base[m > 0] + s * greedy[m > 0]; return p
    fL = [improve(Lmask, s) for s in np.linspace(.1, .9, 7)]; fS = [improve(1 - Lmask, s) for s in np.linspace(.1, .9, 7)]
    Ph, rh = corrupt(P, r, rng, 0, 0.8, 0, mask=Lmask)
    a = b = na = nb = 0
    for pL in fL:
        for pS in fS:
            dt = J(P, r, pL, rho0) - J(P, r, pS, rho0); dh = J(Ph, rh, pL, rho0) - J(Ph, rh, pS, rho0)
            if dt > 0: na += 1; a += dh < 0
            elif dt < 0: nb += 1; b += dh > 0
    R2.append((a, na, b, nb))
    # R3
    Jt = np.array([J(P, r, p, rho0) for p in loc])
    dbar = np.mean([occupancy(P, p, rho0) for p in loc], 0); pibar = np.mean(loc, 0)
    dis = np.mean([tv(loc[i], loc[j]) for i in range(12) for j in range(i + 1, 12)], 0)
    def fit(w, n, g):
        w = w.ravel() / w.sum(); idx = g.choice(S * A, size=n, p=w); counts = np.zeros((S, A, S))
        for k in idx:
            s, aa = divmod(k, A); counts[s, aa, g.choice(S, p=P[s, aa])] += 1
        return (counts + .05) / (counts + .05).sum(-1, keepdims=True)
    res = []
    for w in [dbar[:, None] * pibar, (dbar * dis)[:, None] * np.ones((S, A))]:
        res.append(np.mean([kendalltau(Jt, [J(fit(w, 1000, np.random.default_rng(t)), r, p, rho0) for p in loc])[0] for t in range(20)]))
    R3.append(res)

print("R1 Spearman with tau, mean ± sd over 5 MDPs  [one-step | per-policy |J-Jhat| | contrast alignment | contrast gain]")
for name in R1:
    M = np.array(R1[name])
    f = lambda c: f"{M[:,c].mean():+.2f}±{M[:,c].std():.2f}"
    print(f"   {name:5s} exact-eval:  {f(0)} | {f(1)} | {f(2)} | {f(3)}")
    print(f"   {name:5s} noisy-eval:  {f(4)} | {f(5)} | {f(6)} | {f(7)}")
print("R2 flips at alpha_L=0.8 per MDP: (prefers S-policy | L better), (prefers L-policy | S better)")
for a, na, b, nb in R2: print(f"   {a}/{na}   {b}/{nb}")
R3 = np.array(R3)
print(f"R3 n=1000 localized regime, tau: on-policy {R3[:,0].mean():.3f}±{R3[:,0].std():.3f}, "
      f"disagreement+uniform-actions {R3[:,1].mean():.3f}±{R3[:,1].std():.3f}; wins {int((R3[:,1]>R3[:,0]).sum())}/5")

# ---------------- R4: Monte Carlo inside the model
print("R4 MC returns sampled inside the model (H=60), per-policy return sd and rollouts needed for mean tau>=0.8")
rng = np.random.default_rng(99)
P, r, rho0 = rt.make_mdp(rng); pis = rt.make_policies(P, r, rng)
Jt = np.array([J(P, r, p, rho0) for p in pis])
def mc_pool(Ph, rh, pi, M=6000, H=60, g=None):
    Pc = np.cumsum(Ph, -1); pc = np.cumsum(pi, -1); c0 = np.cumsum(rho0)
    s = (g.random((M, 1)) > c0[None]).sum(1); G = np.zeros(M); disc = 1.0
    for t in range(H):
        a = (g.random((M, 1)) > pc[s]).sum(1); a = np.minimum(a, A - 1)
        G += disc * rh[s, a]; disc *= gamma
        s = np.minimum((g.random((M, 1)) > Pc[s, a]).sum(1), S - 1)
    return G
for k in [0.0, 0.6, 0.9]:
    Ph, rh = corrupt(P, r, rng, 0, k, 0)
    pools = [mc_pool(Ph, rh, p, g=np.random.default_rng(i)) for i, p in enumerate(pis)]
    sds = np.mean([np.std(x) for x in pools]); means = np.array([x.mean() for x in pools])
    gaps = np.median(np.abs(means[:, None] - means[None])[np.triu_indices(len(pis), 1)])
    need = None
    for n in [10, 30, 100, 300, 1000, 3000]:
        taus = [kendalltau(Jt, [rng.choice(x, n).mean() for x in pools])[0] for _ in range(100)]
        if np.mean(taus) >= 0.8: need = n; break
    print(f"   kappa={1-k:.1f}: model return sd {sds:.3f}, median model gap {gaps:.4f}, gap/sd {gaps/sds:.4f}, rollouts needed {need}")
