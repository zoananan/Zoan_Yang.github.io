"""Design A (transparent): forecast errors generated directly with a KNOWN bias process.
    e_{i,t} = mu_{i,t} + lambda_i xi_t + eps_{i,t},  xi_t ~ N(0, s_xi^2) common surprise, eps ~ N(0, s^2).
N = 200 banks in 10 prespecified peer groups of 20; T = 48 quarters; quarters 0..11 are burn-in
(loadings, variance proxies); monitoring starts at t0 = 12; alpha = 0.05 for 'any false certification
by T' for every method (matched criterion).  Truth = the mu array itself (exact).
Usage: python3 design_a.py [reps] [seed]
"""
import sys, json, numpy as np
from math import lgamma, log
from monitor import *

R = int(sys.argv[1]) if len(sys.argv) > 1 else 400
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
N, T, K, NG, t0, alpha, tau = 200, 48, 20, 10, 12, 0.05, 0.25
groups = [np.arange(g * K, (g + 1) * K) for g in range(NG)]
NW = n_windows(T, t0)


def gen(case, excess, rng):
    lam = rng.uniform(0.5, 1.5, (R, N))
    sxi = np.ones((R, T)); sig = np.ones((R, T))
    if case == 'A2 higher risk, correctly forecast': sxi[:, 30:] = 1.6; sig[:, 30:] = 1.6
    xi = rng.standard_normal((R, T)) * sxi
    eps = rng.standard_normal((R, T, N)) * sig[:, :, None]
    mu = np.zeros((R, T, N)); d = tau + excess
    G0 = groups[0]
    if case == 'A3 persistent, peer group': mu[:, 24:, G0] = d
    if case == 'A4 persistent, unknown group':
        for r in range(R): mu[r, 24:, rng.choice(N, K, replace=False)] = d
    if case == 'A5 4-quarter episode': mu[:, 24:28, G0] = d
    if case == 'A6 old bias, then worse':
        mu[:, :, G0] = 0.4; mu[:, 30:, G0] = 0.4 + excess
    if case == 'A7 one-off large losses':
        xi[:, 30] = 6.0; eps[:, 30, G0[0]] = 8.0
    if case == 'A8 system-wide underestimation': mu[:, 24:, :] = d * lam[:, None, :]
    E = mu + lam[:, None, :] * xi[:, :, None] + eps
    return E, mu


def run_groups(E, MU, kind, ref=None, sig2=None):
    """Scan all prespecified groups; returns (first cert for group 0, any false cert, first cert any group)."""
    if kind == 'rel' and sig2 is None:
        sig2 = idio_variance(E)
    cons = group_contrasts(E, MU, groups, 'abs' if kind == 'naive' else kind, sig2)
    logthr = log(NG * NW / alpha)
    res = []
    for g, (X, m, v) in enumerate(cons):
        if kind == 'naive':   # streams treated as independent: v = mean per-bank variance / K (ignores common shock)
            v = np.stack([predictable_var(E[:, :, i], t0) for i in groups[g]], 2).mean(2) / K
        elif kind == 'abs':
            v = predictable_var(X, t0)
        X = clip_upper(X, v)
        rho = np.nanmedian(v[:, t0]) / 100
        res.append(window_scan(X, v, m, tau, t0, logthr, rho, ref=ref))
    false_any = np.any([r['false_any'] for r in res], 0)
    first_any = np.min([r['first'] for r in res], 0)
    return res[0]['first'], false_any, first_any


def run_perbank(E, MU, adjust):
    """Per-bank e-processes (the multi-stream baseline), Bonferroni over banks x windows."""
    logthr = log(N * NW / alpha)
    if adjust:
        sysE, sysM = E.mean(2), MU.mean(2)
    first_g0 = np.full(R, np.inf); false_any = np.zeros(R, bool); first_any = np.full(R, np.inf)
    for i in range(N):
        X, m = E[:, :, i], MU[:, :, i]
        if adjust:
            b = np.nan_to_num(ols_slope_predictable(X, sysE), nan=1.0)
            X, m = X - b * sysE, m - b * sysM
        v = predictable_var(X, t0); rho = np.nanmedian(v[:, t0]) / 100
        X = clip_upper(X, v)
        r = window_scan(X, v, m, tau, t0, logthr, rho)
        false_any |= r['false_any']; first_any = np.minimum(first_any, r['first'])
        if i in groups[0]: first_g0 = np.minimum(first_g0, r['first'])
    return first_g0, false_any, first_any


def run_topk(E, MU):
    """Group discovery: per-bank factor-adjusted window means, take the top-K banks in each window;
    union bound over C(N,K) subsets x windows."""
    sysE, sysM = E.mean(2), MU.mean(2)
    Xs, Ms, Vs = [], [], []
    for i in range(N):
        X, m = E[:, :, i], MU[:, :, i]
        b = np.nan_to_num(ols_slope_predictable(X, sysE), nan=1.0)
        X, m = X - b * sysE, m - b * sysM
        vv = predictable_var(X, t0)
        Xs.append(clip_upper(X, vv)); Ms.append(m); Vs.append(vv)
    X = np.stack(Xs, 2); M = np.stack(Ms, 2); V = np.nan_to_num(np.stack(Vs, 2))
    logC = lgamma(N + 1) - lgamma(K + 1) - lgamma(N - K + 1)
    logthr = logC + log(NW / alpha)
    rho = np.nanmedian(V[:, t0, :]) / K / 100
    first = np.full(R, np.inf); false_any = np.zeros(R, bool); hitG = np.zeros(R)
    cX = np.concatenate([np.zeros((R, 1, N)), np.cumsum(X, 1)], 1)
    cV = np.concatenate([np.zeros((R, 1, N)), np.cumsum(V, 1)], 1)
    cM = np.concatenate([np.zeros((R, 1, N)), np.cumsum(M, 1)], 1)
    for b in range(t0 + 1, T):
        for L in range(2, 13):
            a1 = b - L + 1
            if a1 < t0: break
            wx = (cX[:, b + 1] - cX[:, a1]) / L
            top = np.argsort(-wx, 1)[:, :K]
            take = lambda A: np.take_along_axis(A, top, 1)
            mX = take(wx).mean(1); Vw = take((cV[:, b + 1] - cV[:, a1]) / L ** 2).sum(1) / K ** 2
            mm = take((cM[:, b + 1] - cM[:, a1]) / L).mean(1)
            c = log_e_halfnormal(mX - tau, Vw, rho) >= logthr
            false_any |= c & (mm <= tau)
            nc = c & np.isinf(first); first[nc] = b
    return first, false_any, first


def summarize(res, onset, end=None, anyunit=False):
    first, false_any = (res[2] if anyunit else res[0]), res[1]
    det = np.isfinite(first) & (first >= onset)
    out = dict(false=float(false_any.mean()), detect=float(det.mean()),
               delay=float(np.median(first[det] - onset + 1)) if det.any() else None)
    if end is not None:
        out['actionable'] = float((det & (first < end)).mean())
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(SEED)
    cases = ['A1 stable, calibrated', 'A2 higher risk, correctly forecast', 'A3 persistent, peer group',
             'A4 persistent, unknown group', 'A5 4-quarter episode', 'A6 old bias, then worse',
             'A7 one-off large losses', 'A8 system-wide underestimation']
    results = {}
    print(f"Design A: N={N}, {NG} peer groups of {K}, T={T}, t0={t0}, tau={tau}, alpha={alpha}, reps={R}, seed={SEED}; windows/unit={NW}")
    for excess in (0.5, 1.5):
        for case in cases:
            if excess == 1.5 and case in ('A1 stable, calibrated', 'A2 higher risk, correctly forecast', 'A7 one-off large losses'):
                continue
            E, MU = gen(case, excess, rng)
            onset = 30 if case == 'A6 old bias, then worse' else 24
            end = 28 if case.startswith('A5') else None
            row = {}; au = case.startswith('A4')
            row['per-bank, raw (e-d-Bonferroni type)'] = summarize(run_perbank(E, MU, False), onset, end, au)
            row['per-bank, factor-adjusted'] = summarize(run_perbank(E, MU, True), onset, end, au)
            row['group mean, absolute target'] = summarize(run_groups(E, MU, 'abs'), onset, end, au)
            row['group mean, independence variance (naive)'] = summarize(run_groups(E, MU, 'naive'), onset, end, au)
            row['group, factor-adjusted relative (proposed)'] = summarize(run_groups(E, MU, 'rel'), onset, end, au)
            if case.startswith('A6'):
                row['group, relative to own history (proposed)'] = summarize(run_groups(E, MU, 'rel', ref=(4, 12)), onset, end, au)
            if case.startswith('A4') or case.startswith('A1'):
                row['top-K discovery, factor-adjusted'] = summarize(run_topk(E, MU), onset, end, True)
            results[f"{case} | excess {excess}"] = row
            print(f"\n{case}   (bias excess over tau = {excess} sd)")
            for k, v in row.items():
                print(f"   {k:48s} false={v['false']:.3f}  detect={v['detect']:.3f}  median delay={v['delay']}" + (f"  actionable={v['actionable']:.3f}" if 'actionable' in v else ''))
    json.dump(results, open('../results/out_bank_designA.json', 'w'), indent=1)
