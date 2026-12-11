"""Approach 1 (segment, then test a relevant change in the window contrast) under
two sub-threshold jumps.  Truth: K_delta = 0.  The detector is handed the TRUE first
break tau (most favourable case) and the group S is known (oracle); the only
remaining step is a valid one-sided test of
    H0: avg-corr(after window) - avg-corr(before window) <= delta.
That test is valid for its own (window) hypothesis, yet it certifies a 'qualifying
jump' with probability -> 1 as the window h grows, because the window contrast
sums the two jumps.  Usage: python3 window_overcount.py
"""
import numpy as np

SEED = 7
rho0, a, delta, alpha, k = 0.05, 0.06, 0.10, 0.05, 10
B, REPS = 300, 300


def equi_chol(r):
    return np.linalg.cholesky((1 - r) * np.eye(k) + r * np.ones((k, k)))


def avgcorr(X):
    C = np.corrcoef(X, rowvar=False)
    return (C.sum() - k) / (k * (k - 1))


def certify(Xb, Xa, rng):
    d = avgcorr(Xa) - avgcorr(Xb)
    bs = np.empty(B)
    for b in range(B):
        bs[b] = avgcorr(Xa[rng.integers(0, len(Xa), len(Xa))]) - avgcorr(Xb[rng.integers(0, len(Xb), len(Xb))])
    lo = d - (np.quantile(bs, 1 - alpha) - d)  # basic bootstrap one-sided lower bound
    return lo > delta


def path(h, m, single):
    L0, La, L2 = equi_chol(rho0), equi_chol(rho0 + a), equi_chol(rho0 + 2 * a)
    def draw(n, L):
        return rng.standard_normal((n, k)) @ L.T
    Xb = draw(h, L0)
    if single:
        Xa = draw(h, L2)
    else:
        Xa = np.vstack([draw(m, La), draw(h - m, L2)])
    return Xb, Xa


rng = np.random.default_rng(SEED)
print(f"k={k}, rho0={rho0}, jumps {a}+{a} separated by m days (K_delta=0) vs single {2*a} jump (K_delta=1); delta={delta}, alpha={alpha}, seed={SEED}")
print(f"{'h':>5} {'m':>4} | P(certify) two sub-threshold jumps [should be <= alpha] | single jump [power]")
for h in (125, 250, 500, 1000, 2000):
    for m in (20, 60):
        c2 = np.mean([certify(*path(h, m, False), rng) for _ in range(REPS)])
        c1 = np.mean([certify(*path(h, m, True), rng) for _ in range(REPS)])
        print(f"{h:5d} {m:4d} | {c2:6.3f}{'':45s} | {c1:6.3f}")
