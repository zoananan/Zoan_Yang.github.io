"""Part A: optimisation error vs statistical error for the group search at p = 49.
A_hat = corr(after window) - corr(before window), n = 250 days per window, Gaussian,
baseline equicorrelation 0.05, planted group of size k whose average correlation rises by D.
Usage: python3 dks_bench.py
"""
import sys, numpy as np
from dks import *

SEED = 11
p, n, base = 49, 250, 0.05
rng = np.random.default_rng(SEED)


def sigma(G, D):
    S = (1 - base) * np.eye(p) + base * np.ones((p, p))
    if G is not None:
        for i in G:
            for j in G:
                if i != j: S[i, j] += D
    return S


def A_hat(k, D):
    G = rng.choice(p, k, replace=False) if D > 0 else None
    Lb, La = np.linalg.cholesky(sigma(None, 0)), np.linalg.cholesky(sigma(G, D))
    Xb = rng.standard_normal((n, p)) @ Lb.T; Xa = rng.standard_normal((n, p)) @ La.T
    A = np.corrcoef(Xa, rowvar=False) - np.corrcoef(Xb, rowvar=False); np.fill_diagonal(A, 0)
    return A, (np.sort(G) if G is not None else None)


REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
print(f"p={p}, n={n} per window, base corr={base}, seed={SEED}, reps={REPS}")
print(f"{'k':>3} {'D':>5} | {'t_enum':>7} {'t_milp':>7} {'t_ls':>7} {'t_gr':>7} | {'opt':>6} {'sd(opt)':>7} | {'gap_gr':>7} {'gap_ls':>7} {'%ls=opt':>7} | {'LPbnd-opt':>9} {'rowbnd-opt':>10} | {'J(opt,G)':>8} {'J(ls,G)':>7}")
combos5 = subsets(p, 5)
for k in (5, 8, 12):
    for D in (0.0, 0.10, 0.20):
        rec = []
        for r in range(REPS):
            A, G = A_hat(k, D)
            (mv, mS, bnd, proven), tm = timed(exact_milp, A, k, time_limit=30)
            te = np.nan
            if k == 5 and r < 5:
                (ev, eS), te = timed(exact_enum, A, k, combos5)
                assert abs(ev - mv) < 1e-9, (ev, mv)
            (lv, lS), tl = timed(local_search, A, k, 10, rng)
            gS, tg = timed(greedy, A, k); gv = value(A, gS)
            lpb = lp_bound(A, k); rb = row_bound(A, k)
            jac = lambda S: len(set(S) & set(G)) / len(set(S) | set(G)) if G is not None else np.nan
            rec.append([te, tm, tl, tg, mv, mv - gv, mv - lv, float(abs(mv - lv) < 1e-12), lpb - mv, rb - mv, jac(mS), jac(lS), float(proven)])
        R = np.array(rec)
        med = lambda c: np.nanmedian(R[:, c])
        print(f"{k:3d} {D:5.2f} | {med(0):7.2f} {med(1):7.2f} {med(2):7.3f} {med(3):7.4f} | {np.mean(R[:,4]):6.3f} {np.std(R[:,4]):7.3f} | "
              f"{np.mean(R[:,5]):7.4f} {np.mean(R[:,6]):7.4f} {100*np.mean(R[:,7]):6.0f}% | {np.mean(R[:,8]):9.3f} {np.mean(R[:,9]):10.3f} | "
              f"{np.nanmean(R[:,10]):8.2f} {np.nanmean(R[:,11]):7.2f}   (MILP proven optimal {int(R[:,12].sum())}/{REPS})")
