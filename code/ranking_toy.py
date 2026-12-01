"""
Toy checks for the action-contrast ranking result (derivation A).

Tabular MDP. True model (P, r). Learned model (Phat, rhat). A family of nearby
policies (checkpoint-ranking regime). We check:
  E1  the pairwise PDL identity is exact and the contrast bound holds
  E2  across many random corrupted models, ranking fidelity (Kendall tau)
      is predicted by one-step ACTION-CONTRAST error far better than by
      one-step prediction error or per-policy value error
  E3  uniform contrast attenuation keeps the ranking but shrinks margins,
      so Monte Carlo evaluation needs ~1/kappa^2 more rollouts
  E4  state-dependent attenuation flips rankings in a predictable direction
  E5  derived fix: spend a fixed real-data budget on disagreement states
      with randomized actions, vs. on-policy-style allocation
"""
import os
import numpy as np
from scipy.stats import kendalltau, spearmanr

rng = np.random.default_rng(0)
S, A, gamma = 40, 4, 0.9


def make_mdp(rng):
    P = rng.dirichlet(0.3 * np.ones(S), size=(S, A))          # (S,A,S)
    r = rng.uniform(0, 1, size=(S, A))
    rho0 = rng.dirichlet(np.ones(S))
    return P, r, rho0


def policy_eval(P, r, pi):
    Ppi = np.einsum('sa,sat->st', pi, P)
    rpi = (pi * r).sum(1)
    V = np.linalg.solve(np.eye(S) - gamma * Ppi, rpi)
    Q = r + gamma * P @ V
    return V, Q


def occupancy(P, pi, rho0):
    """normalized discounted state occupancy d(s) = (1-g) sum_t g^t Pr(s_t=s)"""
    Ppi = np.einsum('sa,sat->st', pi, P)
    return (1 - gamma) * np.linalg.solve(np.eye(S) - gamma * Ppi.T, rho0)


def J(P, r, pi, rho0):
    return rho0 @ policy_eval(P, r, pi)[0]


def softmax(x, beta):
    z = beta * (x - x.max(1, keepdims=True))
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def make_policies(P, r, rng, K=14, beta=4.0, noise=0.6):
    """nearby policies: softmax of (Q* + per-policy noise), like checkpoints"""
    V = np.zeros(S)
    for _ in range(500):  # value iteration for Q*
        Q = r + gamma * P @ V
        V = Q.max(1)
    return [softmax(Q + noise * rng.standard_normal((S, A)), beta) for _ in range(K)]


def tv(p, q):
    return 0.5 * np.abs(p - q).sum(-1)


# ---------------------------------------------------------------- E1
def check_identity(P, r, Ph, rh, pi, mu, rho0):
    Vm, Qm = policy_eval(P, r, mu)
    Vmh, Qmh = policy_eval(Ph, rh, mu)
    d = occupancy(P, pi, rho0)
    dh = occupancy(Ph, pi, rho0)
    diff = pi - mu
    term1 = d @ (diff * (Qmh - Qm)).sum(1)
    term2 = (dh - d) @ (diff * Qmh).sum(1)
    lhs = (1 - gamma) * ((J(Ph, rh, pi, rho0) - J(Ph, rh, mu, rho0))
                         - (J(P, r, pi, rho0) - J(P, r, mu, rho0)))
    TVs = tv(pi, mu)
    span = lambda X: X.max(1) - X.min(1)
    bound = d @ (TVs * span(Qmh - Qm)) + np.abs(dh - d) @ (TVs * span(Qmh))
    # naive per-policy simulation-lemma style requirement for comparison:
    naive = abs(J(Ph, rh, pi, rho0) - J(P, r, pi, rho0)) + abs(J(Ph, rh, mu, rho0) - J(P, r, mu, rho0))
    return lhs, term1 + term2, bound, (1 - gamma) * naive


# ---------------------------------------------------------------- corruptions
def corrupt(P, r, rng, a_common, a_contrast, a_random, mask=None):
    """three error channels:
       common-mode: action-independent shift of next-state dist + reward bias
       contrast-collapse: shrink action effects toward per-state mean
       random: unstructured per-(s,a) noise
    """
    Pbar = P.mean(1, keepdims=True)
    rbar = r.mean(1, keepdims=True)
    alpha = a_contrast * (np.ones((S, 1, 1)) if mask is None else mask[:, None, None])
    Ph = (1 - alpha) * P + alpha * Pbar
    rh = (1 - alpha[:, :, 0]) * r + alpha[:, :, 0] * rbar
    # common-mode: same mixture target for every action in a state
    q = rng.dirichlet(0.3 * np.ones(S), size=(S, 1))
    Ph = (1 - a_common) * Ph + a_common * q
    rh = rh + a_common * rng.standard_normal((S, 1))
    # random channel
    noise = rng.dirichlet(0.3 * np.ones(S), size=(S, A))
    Ph = (1 - a_random) * Ph + a_random * noise
    rh = rh + 0.5 * a_random * rng.standard_normal((S, A))
    return Ph, rh


def diagnostics(P, r, Ph, rh, pis, rho0):
    dbar = np.mean([occupancy(P, p, rho0) for p in pis], 0)
    # one-step prediction error under policy-set occupancy (what FVD/PSNR-style metrics proxy)
    pibar = np.mean(pis, 0)
    one_step = dbar @ (pibar * tv(Ph, P)).sum(1)
    # one-step action-contrast error (what What-If-style paired metrics proxy)
    con = 0.0
    for a in range(A):
        for b in range(a + 1, A):
            dP = (Ph[:, a] - Ph[:, b]) - (P[:, a] - P[:, b])
            con = con + dbar @ (0.5 * np.abs(dP).sum(1))
    con /= A * (A - 1) / 2
    Jt = np.array([J(P, r, p, rho0) for p in pis])
    Jh = np.array([J(Ph, rh, p, rho0) for p in pis])
    abs_err = np.mean(np.abs(Jh - Jt))
    tau = kendalltau(Jt, Jh)[0]
    return one_step, con, abs_err, tau


def main():
    P, r, rho0 = make_mdp(rng)
    pis = make_policies(P, r, rng)
    Jt = np.array([J(P, r, p, rho0) for p in pis])
    print(f"true J range {Jt.min():.3f}..{Jt.max():.3f}, spread sd {Jt.std():.4f}")

    # E1
    Ph, rh = corrupt(P, r, rng, 0.2, 0.3, 0.1)
    worst_gap = 0
    tight = []
    for i in range(len(pis)):
        for j in range(len(pis)):
            if i == j: continue
            lhs, ident, bound, naive = check_identity(P, r, Ph, rh, pis[i], pis[j], rho0)
            worst_gap = max(worst_gap, abs(lhs - ident))
            assert abs(lhs) <= bound + 1e-9
            tight.append((abs(lhs), bound, naive))
    tight = np.array(tight)
    print(f"E1 identity max |lhs-rhs| = {worst_gap:.2e}; bound holds on all pairs")
    print(f"   median actual {np.median(tight[:,0]):.4f}, contrast bound {np.median(tight[:,1]):.4f}, "
          f"sum of per-policy errors {np.median(tight[:,2]):.4f}")

    # E2: many random models
    rows = []
    for _ in range(400):
        ac, ak, ar = rng.uniform(0, 0.5), rng.uniform(0, 0.9), rng.uniform(0, 0.3)
        Ph, rh = corrupt(P, r, rng, ac, ak, ar)
        rows.append(diagnostics(P, r, Ph, rh, pis, rho0))
    rows = np.array(rows)
    one, con, abse, tau = rows.T
    print("E2 Spearman corr with Kendall tau across 400 corrupted models:")
    print(f"   one-step prediction error : {spearmanr(one, tau)[0]:+.3f}")
    print(f"   per-policy |J-Jhat| error  : {spearmanr(abse, tau)[0]:+.3f}")
    print(f"   one-step contrast error    : {spearmanr(con, tau)[0]:+.3f}")
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e2_rows.npy'), rows)

    # E3: uniform attenuation only
    print("E3 uniform contrast attenuation (no other error):")
    for k in [0.0, 0.3, 0.6, 0.8, 0.9]:
        Ph, rh = corrupt(P, r, rng, 0, k, 0)
        Jh = np.array([J(Ph, rh, p, rho0) for p in pis])
        dt = Jt[:, None] - Jt[None]
        dh = Jh[:, None] - Jh[None]
        m = np.abs(dt) > 1e-9
        ratio = np.median(dh[m] / dt[m])
        # MC rollouts needed for tau>=0.9 under per-episode return sd sigma
        sigma = 1.0
        need = None
        for n in [10, 30, 100, 300, 1000, 3000, 10000, 30000]:
            taus = [kendalltau(Jt, Jh + sigma / np.sqrt(n) * rng.standard_normal(len(Jh)))[0] for _ in range(200)]
            if np.mean(taus) >= 0.8:
                need = n; break
        print(f"   kappa=1-alpha={1-k:.1f}: exact tau={kendalltau(Jt,Jh)[0]:.3f}, "
              f"median margin ratio={ratio:.3f}, rollouts/policy for mean tau>=0.8: {need}")

    # E4: state-dependent attenuation flips rankings
    # policies that differ from a base only on 'latent' states L vs only on 'salient' states Sal
    base = pis[0]
    Vs = np.zeros(S)
    for _ in range(500):
        Qs = r + gamma * P @ Vs; Vs = Qs.max(1)
    greedy = np.eye(A)[Qs.argmax(1)]
    Lset = rng.permutation(S)[: S // 2]
    Lmask = np.zeros(S); Lmask[Lset] = 1
    def improve(region_mask, step):
        pi = base.copy()
        pi[region_mask > 0] = (1 - step) * base[region_mask > 0] + step * greedy[region_mask > 0]
        return pi
    fam_L = [improve(Lmask, s) for s in np.linspace(0.1, 0.9, 7)]
    fam_S = [improve(1 - Lmask, s) for s in np.linspace(0.1, 0.9, 7)]
    print("E4 attenuation only on 'latent' states (where friction/mass would live):")
    for k in [0.0, 0.5, 0.8, 0.95]:
        Ph, rh = corrupt(P, r, rng, 0, k, 0, mask=Lmask)
        flips_LS = flips_SL = tot_LS = tot_SL = 0
        for pL in fam_L:
            for pS in fam_S:
                dt = J(P, r, pL, rho0) - J(P, r, pS, rho0)
                dh = J(Ph, rh, pL, rho0) - J(Ph, rh, pS, rho0)
                if dt > 0:
                    tot_LS += 1; flips_LS += dh < 0
                elif dt < 0:
                    tot_SL += 1; flips_SL += dh > 0
        print(f"   alpha_L={k:.2f}: P(model prefers S-policy | L truly better) = {flips_LS}/{tot_LS}; "
              f"P(model prefers L-policy | S truly better) = {flips_SL}/{tot_SL}")

    # E5: derived data-allocation fix
    print("E5 fixed real-data budget for fitting Phat (tabular MLE + Dirichlet prior):")
    dbar = np.mean([occupancy(P, p, rho0) for p in pis], 0)
    pibar = np.mean(pis, 0)
    disagree = np.mean([tv(pis[i], pis[j]) for i in range(len(pis)) for j in range(i + 1, len(pis))], 0)
    def fit(weights_sa, n):
        counts = np.zeros((S, A, S))
        w = weights_sa.ravel() / weights_sa.sum()
        idx = rng.choice(S * A, size=n, p=w)
        for k in idx:
            s, a = divmod(k, A)
            s2 = rng.choice(S, p=P[s, a])
            counts[s, a, s2] += 1
        prior = 0.05
        return (counts + prior) / (counts + prior).sum(-1, keepdims=True)
    lam = 0.05
    alloc = {
        'on-policy (d_bar x pi_bar)': dbar[:, None] * pibar,
        'uniform over (s,a)': np.ones((S, A)),
        'derived: d_bar x (lam+disagree) x uniform a': (dbar * (lam + disagree))[:, None] * np.ones((S, A)),
    }
    for n in [2000, 8000]:
        res = {k: [] for k in alloc}
        for trial in range(20):
            for k, w in alloc.items():
                Ph = fit(w, n)
                Jh = np.array([J(Ph, r, p, rho0) for p in pis])
                res[k].append(kendalltau(Jt, Jh)[0])
        print(f"   budget n={n}: " + "; ".join(f"{k}: tau={np.mean(v):.3f}±{np.std(v)/np.sqrt(len(v)):.3f}" for k, v in res.items()))


if __name__ == '__main__':
    main()
