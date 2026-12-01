"""
Hidden-variable bias of context-limited world models (derivation D).

Task (probe-then-grasp): friction theta in {slippery, sticky} is drawn once per episode.
  t=0   observe start; act probe (cost c) or wait
  t=1   observe slip/noslip (evidence, accuracy q) if probed, else none; act go
  t=2..D-1 observe blank (no information); act go
  t=D   observe decide; act gentle or firm
  t=D+1 observe success/fail; success prob s_hi if grip matches theta (slippery->gentle, sticky->firm) else s_lo
Observations carry the time index, so a window always knows the phase.

World model with context k: predicts o_{t+1} from the last k observations (and actions between them) plus a_t.
We build the Bayes-optimal such model for a data-collection policy beta by exact enumeration
(infinite data), then evaluate history-dependent policies in it exactly.

Predictions (see write-up):
  P3  with random data and k <= G+1 (evidence outside the window at the decision),
      J_model(fixed) = J(fixed) and J_model(adaptive) = (s_hi+s_lo)/2 - c, so the model ranks fixed above adaptive
  window threshold: correct ranking iff k >= G+2 (window at the decision reaches back to the evidence)
  gain at decision histories is 0 (symmetric prior) or negative (asymmetric prior)
  expert data: every grip gets the expert's accuracy; fixed policies inflated, adaptive still ranked last
"""
import itertools
from collections import defaultdict
import numpy as np
from scipy.stats import kendalltau

THETAS = ('slippery', 'sticky')
MATCH = {'slippery': 'gentle', 'sticky': 'firm'}


class Task:
    def __init__(self, G=4, q=0.9, s_hi=0.9, s_lo=0.3, c=0.05, prior=0.5):
        self.G, self.q, self.s_hi, self.s_lo, self.c = G, q, s_hi, s_lo, c
        self.prior = {'slippery': prior, 'sticky': 1 - prior}
        self.D = G + 2

    def actions(self, t):
        if t == 0: return ('probe', 'wait')
        if t == self.D: return ('gentle', 'firm')
        return ('go',)

    def step(self, theta, t, o, a):
        """true next-observation distribution given theta"""
        D = self.D
        if t == 0:
            if a == 'probe':
                p = self.q if theta == 'slippery' else 1 - self.q
                return {(1, 'slip'): p, (1, 'noslip'): 1 - p}
            return {(1, 'none'): 1.0}
        if t < D - 1: return {(t + 1, 'blank'): 1.0}
        if t == D - 1: return {(t + 1, 'decide'): 1.0}
        if t == D:
            s = self.s_hi if MATCH[theta] == a else self.s_lo
            return {(t + 1, 'success'): s, (t + 1, 'fail'): 1 - s}
        raise ValueError

    def reward(self, a, o_next):
        return (-self.c if a == 'probe' else 0.0) + (1.0 if o_next[1] == 'success' else 0.0)

    def terminal(self, o):
        return o[0] == self.D + 1


# ---------------------------------------------------------------- policies (functions of the full history)
def evidence(h):
    return h[2][1] if len(h) > 2 else None   # o_1 token


def make_policy(p_probe, rule, default='firm', eps=0.0):
    """rule: 'fixed' ignores evidence; 'adapt' grips by evidence; 'anti' grips against it."""
    def pi(task, h):
        t = h[-1][0]
        if t == 0: return {'probe': p_probe, 'wait': 1 - p_probe}
        if t != task.D: return {'go': 1.0}
        z = evidence(h)
        if rule == 'fixed' or z == 'none':
            g = default
        else:
            says = 'gentle' if z == 'slip' else 'firm'
            g = says if rule == 'adapt' else ('firm' if says == 'gentle' else 'gentle')
        other = 'firm' if g == 'gentle' else 'gentle'
        return {g: 1 - eps / 2, other: eps / 2} if eps else {g: 1.0}
    return pi


POLICIES = {
    'fixed firm': make_policy(0.0, 'fixed', 'firm'),
    'fixed gentle': make_policy(0.0, 'fixed', 'gentle'),
    'fixed random grip': make_policy(0.0, 'fixed', 'firm', eps=1.0),
    'adaptive': make_policy(1.0, 'adapt'),
    'adaptive, noisy grip': make_policy(1.0, 'adapt', eps=0.4),
    'probes half the time': make_policy(0.5, 'adapt', 'firm'),
    'probes, ignores evidence': make_policy(1.0, 'fixed', 'firm'),
    'probes, grips against evidence': make_policy(1.0, 'anti'),
}


# ---------------------------------------------------------------- exact values
def true_value(task, pi):
    def rec(theta, h):
        o = h[-1]
        if task.terminal(o): return 0.0
        v = 0.0
        for a, pa in pi(task, h).items():
            if pa == 0: continue
            for o2, po in task.step(theta, o[0], o, a).items():
                v += pa * po * (task.reward(a, o2) + rec(theta, h + [a, o2]))
        return v
    return sum(task.prior[th] * rec(th, [(0, 'start')]) for th in THETAS)


def window_key(h, a, k):
    w = h[-(2 * k - 1):] if len(h) > 2 * k - 1 else h
    return tuple(w) + (a,)


def bayes_window_model(task, beta, k):
    """P_beta(o_{t+1} | window_k, a_t), by exact enumeration of beta's trajectories."""
    joint = defaultdict(lambda: defaultdict(float))
    def rec(theta, h, p):
        o = h[-1]
        if task.terminal(o): return
        for a, pa in beta(task, h).items():
            if pa == 0: continue
            key = window_key(h, a, k)
            for o2, po in task.step(theta, o[0], o, a).items():
                joint[key][o2] += p * pa * po
                rec(theta, h + [a, o2], p * pa * po)
    for th in THETAS:
        rec(th, [(0, 'start')], task.prior[th])
    model = {}
    for key, d in joint.items():
        z = sum(d.values()); model[key] = {o2: v / z for o2, v in d.items()}
    return model


def model_value(task, model, pi, k):
    def rec(h):
        o = h[-1]
        if task.terminal(o): return 0.0
        v = 0.0
        for a, pa in pi(task, h).items():
            if pa == 0: continue
            key = window_key(h, a, k)
            if key not in model:
                raise KeyError(f'model never saw {key}')
            for o2, po in model[key].items():
                v += pa * po * (task.reward(a, o2) + rec(h + [a, o2]))
        return v
    return rec([(0, 'start')])


# data-collection policies
beta_random = make_policy(0.5, 'fixed', eps=1.0)            # probes half the time, grips at random
def beta_expert(task, h):                                    # adaptive expert: usually probes, grips by evidence
    t = h[-1][0]
    if t == 0: return {'probe': 0.9, 'wait': 0.1}
    if t != task.D: return {'go': 1.0}
    z = evidence(h)
    if z == 'none': return {'gentle': 0.5, 'firm': 0.5}
    says = 'gentle' if z == 'slip' else 'firm'
    other = 'firm' if says == 'gentle' else 'gentle'
    return {says: 0.95, other: 0.05}


def run():
    np.set_printoptions(precision=3, suppress=True)
    task = Task(G=4)
    names = list(POLICIES)
    J = np.array([true_value(task, POLICIES[n]) for n in names])
    print(f"Task: gap G={task.G}, decision at t={task.D}; window must have k >= {task.G + 2} to see the evidence at the decision\n")
    print("E1  true values and Bayes-optimal window-model values (random data)")
    header = f"{'policy':32s}{'true':>7s}" + ''.join(f"{'k='+str(k):>7s}" for k in (1, 3, 5, 6, 7))
    print(header)
    vals = {}
    for k in (1, 3, 5, 6, 7):
        m = bayes_window_model(task, beta_random, k)
        vals[k] = np.array([model_value(task, m, POLICIES[n], k) for n in names])
    for i, n in enumerate(names):
        print(f"{n:32s}{J[i]:7.3f}" + ''.join(f"{vals[k][i]:7.3f}" for k in (1, 3, 5, 6, 7)))
    print("Kendall tau vs truth:      " + ''.join(f"{kendalltau(J, vals[k])[0]:7.2f}" for k in (1, 3, 5, 6, 7)))
    pred_adapt = (task.s_hi + task.s_lo) / 2 - task.c
    print(f"Prediction P3 for 'adaptive' when k <= G+1: (s_hi+s_lo)/2 - c = {pred_adapt:.3f}")

    print("\nE2  does the model rank 'adaptive' above 'fixed firm'? (truth: yes)  rows G, cols k=1..9")
    print("     " + ''.join(f"{k:>3d}" for k in range(1, 10)))
    for G in range(0, 7):
        t = Task(G=G); row = ''
        for k in range(1, 10):
            m = bayes_window_model(t, beta_random, k)
            ok = model_value(t, m, POLICIES['adaptive'], k) > model_value(t, m, POLICIES['fixed firm'], k)
            row += '  Y' if ok else '  .'
        print(f"G={G}: {row}   (threshold predicted at k={G+2})")

    print("\nE3  contrast at the decision, after seeing 'slip': value(gentle) - value(firm)")
    for prior in (0.5, 0.3):
        t = Task(G=4, prior=prior)
        # true contrast given full history with evidence 'slip'
        post_s = prior * t.q / (prior * t.q + (1 - prior) * (1 - t.q))
        true_c = (post_s - (1 - post_s)) * (t.s_hi - t.s_lo)
        h = [(0, 'start'), 'probe', (1, 'slip')]
        for tt in range(1, t.D):
            h += ['go', (tt + 1, 'blank' if tt + 1 < t.D else 'decide')]
        out = f"prior(slippery)={prior}: true {true_c:+.3f}"
        for k in (3, 6):
            m = bayes_window_model(t, beta_random, k)
            def succ(a):
                return m[window_key(h, a, k)].get((t.D + 1, 'success'), 0.0)
            mc = succ('gentle') - succ('firm')
            out += f"; model k={k}: {mc:+.3f} (gain {mc / true_c:+.2f})"
        print(out)

    print("\nE4  data from an adaptive expert instead of random play (k=3, G=4)")
    m = bayes_window_model(task, beta_expert, 3)
    vexp = np.array([model_value(task, m, POLICIES[n], 3) for n in names])
    for i, n in enumerate(names):
        print(f"{n:32s} true {J[i]:.3f}  model {vexp[i]:.3f}")
    print(f"Kendall tau vs truth: {kendalltau(J, vexp)[0]:.2f}")


if __name__ == '__main__':
    run()
