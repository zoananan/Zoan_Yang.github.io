"""Four data-generating cases + a certification procedure ('CERT') for the
excursion-count target N_{delta,eta} at a prespecified block resolution.

Model: r_t = B f_t + diag(sigma) e_t,  f_t ~ N(0, s_t^2 diag(1, .5^2, .5^2)),  e_t ~ N(0, R_t)
p = 49 assets, q = 3 factors, T = 3000 days; reference window = days 1..500 (the risk model's
calibration window); evaluation blocks = 10 consecutive blocks of 250 days.
R_t = 0.95 I + 0.05 J, plus +increment on an unknown group G (k = 8).

Target (block resolution):  E_b = Rbar_b - R_ref,  M_b = max_{|S|=k} avg_{i<l in S} E_b,il.
N = # upcrossings of M_b: from <= delta - eta (start state: reference, M=0) to > delta.

CERT: c = (1-alpha) bootstrap quantile of max_b sup_S |E*_b(S) - E_hat_b(S)|, computed with the
row-sum UPPER bound (valid, conservative).  Block b is
   ABOVE  if  E_hat_b(S_b) - c > delta   (S_b from fast local search: any feasible S is valid)
   BELOW  if  UB(E_hat_b) + c < delta - eta   (needs an upper bound on the max, never a heuristic)
L = number of ABOVE blocks that follow the start or a BELOW block since the last counted ABOVE.
On the event {all certifications correct} (prob >= 1 - alpha):  L <= N.  No spacing assumption.

Usage: python3 cases.py [reps]   -> prints table; writes one replicate per case to ../data/
"""
import sys, os, numpy as np
from multiprocessing import Pool
from dks import local_search, row_bound

p, q, k, T, REF, W, NB = 49, 3, 8, 3000, 500, 250, 10
alpha, B = 0.05, 200
SCALES = {  # name: (delta, eta, single jump, each of two jumps)
    'brief (delta=.10; .12 vs .06+.06)': (0.10, 0.05, 0.12, 0.06),
    'detectable (delta=.25; .40 vs .20+.20)': (0.25, 0.10, 0.40, 0.20),
}


def corr(X):
    C = np.corrcoef(X, rowvar=False); np.fill_diagonal(C, 0); return C


def gen(case, scale, rng):
    delta, eta, j1, j2 = SCALES[scale]
    Bl = np.column_stack([rng.normal(1, .3, p), rng.normal(0, .5, p), rng.normal(0, .5, p)])
    sig = rng.uniform(.8, 1.5, p)
    G = np.sort(rng.choice(p, k, replace=False))
    inc = np.zeros(T)                       # increment of within-G correlation at each day
    s = np.ones(T)                          # factor volatility multiplier
    if case == 2: s[1500:] = 2.5
    if case == 3: inc[1500:] = j1
    if case == 4: inc[1000:] = j2; inc[2000:] = 2 * j2
    F = rng.standard_normal((T, q)) * np.array([1, .5, .5]) * s[:, None]
    E = np.empty((T, p))
    base = .95 * np.eye(p) + .05 * np.ones((p, p))
    for lev in np.unique(inc):
        R = base.copy()
        R[np.ix_(G, G)] += lev; np.fill_diagonal(R, 1)
        idx = np.where(inc == lev)[0]
        E[idx] = rng.standard_normal((len(idx), p)) @ np.linalg.cholesky(R).T
    X = F @ Bl.T + E * sig
    # truth at block resolution
    Mb = np.array([inc[REF + b * W: REF + (b + 1) * W].mean() for b in range(NB)])
    def count_up(M):
        n, st = 0, 'below'
        for m in M:
            if st == 'below' and m > delta: n += 1; st = 'above'
            elif st == 'above' and m <= delta - eta: st = 'below'
        return n
    N = count_up(Mb)
    jumps = np.diff(np.concatenate([[0], np.unique(inc)]))   # distinct jumps in order
    Kdelta = int(np.sum(jumps > delta)) if case in (3, 4) else 0
    first_true = int(np.argmax(Mb > delta)) if N > 0 else None
    return X, F, Bl, E * sig, N, Kdelta, first_true


def cert(Res, delta, eta, rng):
    ref = Res[:REF]
    blocks = [Res[REF + b * W: REF + (b + 1) * W] for b in range(NB)]
    Cref = corr(ref)
    Eh = [corr(Xb) - Cref for Xb in blocks]
    sups = np.empty(B)
    for bb in range(B):
        Cr = corr(ref[rng.integers(0, REF, REF)])
        m = 0.0
        for b, Xb in enumerate(blocks):
            Dv = (corr(Xb[rng.integers(0, W, W)]) - Cr) - Eh[b]
            m = max(m, row_bound(Dv, k), row_bound(-Dv, k))
        sups[bb] = m
    c = np.quantile(sups, 1 - alpha)
    L, st, first = 0, 'below', None
    for b in range(NB):
        lo = local_search(Eh[b], k, 3, rng)[0]
        hi = row_bound(Eh[b], k)
        if st == 'below' and lo - c > delta:
            L += 1; st = 'above'; first = b if first is None else first
        elif st == 'above' and hi + c < delta - eta:
            st = 'below'
    return L, first, c


def resid(X, F, Bl, mode):
    if mode == 'known B': return X - F @ Bl.T
    if mode == 'estimated B':
        Bh = np.linalg.lstsq(F, X, rcond=None)[0]; return X - F @ Bh
    return X  # 'raw returns'


def task(args):
    case, scale, mode, seed = args
    rng = np.random.default_rng(seed)
    X, F, Bl, _, N, Kd, ft = gen(case, scale, rng)
    delta, eta = SCALES[scale][:2]
    L, first, c = cert(resid(X, F, Bl, mode), delta, eta, rng)
    loc = abs(first - ft) * W if (first is not None and ft is not None) else np.nan
    return case, scale, mode, N, Kd, L, loc, c


if __name__ == '__main__':
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    jobs = []
    for scale in SCALES:
        for case in (1, 2, 3, 4):
            modes = ['known B', 'estimated B'] + (['raw returns'] if case == 2 else [])
            for mode in modes:
                for r in range(reps):
                    jobs.append((case, scale, mode, 1000 * case + r))   # common random numbers across modes/scales
    with Pool(4) as pool:
        out = pool.map(task, jobs, chunksize=4)
    print(f"p={p}, q={q}, k={k}, T={T}, ref={REF}, blocks={NB}x{W}, alpha={alpha}, B={B}, reps={reps}, seeds=1000*case+rep")
    print(f"{'scale':40s} {'case':>4} {'mode':>12} | {'N':>2} {'K_d':>3} | {'P(L>N)':>7} {'P(L>=1)':>7} {'E[L]':>5} | {'|loc| days':>10} {'c':>6}")
    for scale in SCALES:
        for case in (1, 2, 3, 4):
            for mode in ('known B', 'estimated B', 'raw returns'):
                R = [o for o in out if o[0] == case and o[1] == scale and o[2] == mode]
                if not R: continue
                N, Kd = R[0][3], R[0][4]
                L = np.array([o[5] for o in R]); loc = np.array([o[6] for o in R]); c = np.mean([o[7] for o in R])
                print(f"{scale:40s} {case:4d} {mode:>12} | {N:2d} {Kd:3d} | {np.mean(L > N):7.3f} {np.mean(L >= 1):7.3f} {L.mean():5.2f} | "
                      f"{(np.nanmean(loc) if np.isfinite(loc).any() else np.nan):10.1f} {c:6.3f}")
    # export one replicate per case (detectable scale) for the R comparison
    os.makedirs('../data', exist_ok=True)
    for case in (1, 2, 3, 4):
        rng = np.random.default_rng(1000 * case)
        X, F, Bl, Res, N, Kd, ft = gen(case, 'detectable (delta=.25; .40 vs .20+.20)', rng)
        np.savetxt(f'../data/case{case}_returns.csv', X, delimiter=',', fmt='%.6f')
        np.savetxt(f'../data/case{case}_resid_knownB.csv', X - F @ Bl.T, delimiter=',', fmt='%.6f')
