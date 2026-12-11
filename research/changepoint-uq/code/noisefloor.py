"""Noise floor: 95% quantile of  sup_{|S|=k} avg_S [C_hat(block) - C_hat(reference)]  when NOTHING changes.
A block can be certified 'above delta' only if its elevation exceeds delta + (this quantile, one block;
more with several blocks).  Computed by Monte Carlo under the null with local search (gap to exact
~2e-4 at p=49, see dks_bench) and with the row-sum upper bound used for valid calibration.
p = 49, base equicorrelation 0.05, reference window 750 days.  Usage: python3 noisefloor.py
"""
import numpy as np
from dks import local_search, row_bound

SEED, p, REF, REPS = 5, 49, 750, 200
rng = np.random.default_rng(SEED)
L = np.linalg.cholesky(.95 * np.eye(p) + .05 * np.ones((p, p)))


def corr(X):
    C = np.corrcoef(X, rowvar=False); np.fill_diagonal(C, 0); return C


print(f"p={p}, reference={REF} days, reps={REPS}, seed={SEED}; entries = 95% quantile of the null sup (heuristic~exact / row-sum UB)")
print(f"{'w (days)':>9} " + " ".join(f"{'k='+str(k):>15}" for k in (5, 8, 12)))
for w in (21, 63, 125, 250, 500, 1000):
    row = []
    for k in (5, 8, 12):
        ls, ub = [], []
        for _ in range(REPS):
            A = corr(rng.standard_normal((w, p)) @ L.T) - corr(rng.standard_normal((REF, p)) @ L.T)
            ls.append(local_search(A, k, 3, rng)[0]); ub.append(row_bound(A, k))
        row.append(f"{np.quantile(ls, .95):6.3f} / {np.quantile(ub, .95):5.3f}")
    print(f"{w:9d} " + " ".join(f"{r:>15}" for r in row))
