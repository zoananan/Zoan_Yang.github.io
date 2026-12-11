"""Part B: does an approximate group search support a valid relevant-change test?
Composite null H0: max_{|S|=k} D(S) <= delta  vs  H1: some S has D(S) > delta.
Statistic T = A_hat(S_obs) for a group S_obs found by solver X (any feasible S).
Reject if T > delta + c, where c = (1-alpha)-quantile of the bootstrap SUP of the
centred process  sup_S [A*(S) - A_hat(S)]  computed by solver Y.
  * Validity needs: the observed S is any feasible set (T <= A_hat(S_obs)), and c >= the
    true quantile of sup_S [A_hat(S) - A(S)] -> Y must be exact or an UPPER bound.
  * A heuristic used for Y under-estimates the sup -> c too small -> anti-conservative.
p = 20, k = 4 so that exact enumeration is cheap; n = 250 days per window.
Usage: python3 calib.py [reps]
"""
import sys, numpy as np
from dks import *

SEED = 3
p, k, n, base, delta, alpha, B = 20, 4, 250, 0.05, 0.10, 0.05, 200
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rng = np.random.default_rng(SEED)
combos = subsets(p, k)


def corr(X):
    C = np.corrcoef(X, rowvar=False); np.fill_diagonal(C, 0); return C


def sig(D, G):
    S = (1 - base) * np.eye(p) + base * np.ones((p, p))
    for i in G:
        for j in G:
            if i != j: S[i, j] += D
    return S


SOLVERS = {
    'exact': lambda A: exact_enum(A, k, combos)[0],
    'greedy': lambda A: value(A, greedy(A, k)),
    'localsearch': lambda A: local_search(A, k, 3, rng)[0],
    'rowbound(UB)': lambda A: row_bound(A, k),
}


def one(D):
    G = rng.choice(p, k, replace=False)
    Xb = rng.standard_normal((n, p)) @ np.linalg.cholesky(sig(0, G)).T
    Xa = rng.standard_normal((n, p)) @ np.linalg.cholesky(sig(D, G)).T
    A = corr(Xa) - corr(Xb)
    Apop = sig(D, G) - sig(0, G); np.fill_diagonal(Apop, 0)
    truesup = exact_enum(A - Apop, k, combos)[0]
    T = {'exact': exact_enum(A, k, combos)[0], 'greedy': value(A, greedy(A, k)), 'localsearch': local_search(A, k, 3, rng)[0]}
    sups = {y: np.empty(B) for y in SOLVERS}
    for b in range(B):
        Ab = corr(Xa[rng.integers(0, n, n)]) - corr(Xb[rng.integers(0, n, n)])
        Dev = Ab - A
        for y, f in SOLVERS.items():
            sups[y][b] = f(Dev)
    c = {y: np.quantile(s, 1 - alpha) for y, s in sups.items()}
    o = {(x, y): float(T[x] > delta + c[y]) for x in T for y in c}
    o.update({('COVERAGE FAILURE', y): float(truesup > c[y]) for y in c})
    return o, c


print(f"p={p}, k={k}, n={n}/window, base={base}, delta={delta}, alpha={alpha}, B={B}, reps={REPS}, seed={SEED}")
for D in (0.10, 0.30, 0.40):   # D = delta is the least-favourable boundary null
    res, cs = [], []
    for r in range(REPS):
        o, c = one(D); res.append(o); cs.append(c)
    lab = 'SIZE (boundary null, D=delta)' if D == delta else f'POWER (D={D})'
    print(f"\n{lab}; mean critical value c: " + ", ".join(f"{y}={np.mean([c[y] for c in cs]):.3f}" for y in SOLVERS))
    print(f"{'observed \\ calibration':>24} " + " ".join(f"{y:>13}" for y in SOLVERS))
    for x in ('exact', 'greedy', 'localsearch', 'COVERAGE FAILURE'):
        print(f"{x:>24} " + " ".join(f"{np.mean([o[(x, y)] for o in res]):13.3f}" for y in SOLVERS))
