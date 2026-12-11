"""Design B (end-to-end): a changing economic mechanism, and a forecaster RE-ESTIMATED EACH QUARTER on
past data only.  Truth (the conditional bias of the deployed forecast) is computed exactly.

Mechanism (outcome = standardized loss rate, e.g. net charge-offs / loans):
    Y_{i,t} = a_i + beta * x_{i,t-1} + gamma_i(t) + lambda_i * xi_t + eps_{i,t}
    x_{i,t} = phi x_{i,t-1} + sqrt(1-phi^2) u_{i,t}          observed bank-level driver (AR(1), var 1)
    xi_t    = rho_xi xi_{t-1} + sqrt(1-rho_xi^2) w_t         common surprise (iid when rho_xi = 0)
    gamma_i(t): an UNOBSERVED shift (the thing the model misses), e.g. delta0 for group 0 from t1.
Forecaster: rolling-window pooled fixed-effects OLS of Y_s on x_{s-1}, s in [t-W, t-1]:
    mhat_{i,t|t-1} = ahat_i + bhat * x_{i,t-1}.          (h = 2: uses data up to t-2 and E[x_{t-1}|x_{t-2}])
Exact truth: mu_{i,t} = E[Y_{i,t} | F_{t-1}] - mhat_{i,t|t-1}
             = a_i + beta x_{i,t-1} + gamma_i(t) + lambda_i rho_xi xi_{t-1} - mhat_{i,t|t-1}
(for h = 2 the conditional mean given F_{t-2} is used and the monitor interleaves odd/even quarters).
Usage: python3 design_b.py [reps] [seed]
"""
import sys, json, numpy as np
from math import log
from scipy.stats import norm
from monitor import log_e_halfnormal, predictable_var, clip_upper, ols_slope_predictable, n_windows

R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2027
N, K, NG, T, t0, t1, alpha, tau = 200, 20, 10, 64, 24, 32, 0.05, 0.25
phi, beta = 0.7, 0.8
groups = [np.arange(g * K, (g + 1) * K) for g in range(NG)]
G0 = groups[0]


def simulate(rng, W=8, delta0=0.0, driver_shift=0.0, system_shift=0.0, rho_xi=0.0, tails='normal',
             miss=0.0, h=1, oneoff=False, Wmax=26):
    """Returns E (errors, nan where unobserved by the monitor), MU (exact conditional bias), Y."""
    Tb = T + Wmax
    a = rng.normal(0, 0.5, (R, 1, N))
    lam = rng.uniform(0.5, 1.5, (R, 1, N))
    x = np.zeros((R, Tb, N)); x[:, 0] = rng.standard_normal((R, N))
    for t in range(1, Tb):
        x[:, t] = phi * x[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal((R, N))
    if driver_shift:                               # risk rises through the OBSERVED driver (model adapts correctly)
        x[:, Wmax + t1 - 1:, G0] += driver_shift
    xi = np.zeros((R, Tb)); xi[:, 0] = rng.standard_normal(R)
    for t in range(1, Tb):
        xi[:, t] = rho_xi * xi[:, t - 1] + np.sqrt(1 - rho_xi ** 2) * rng.standard_normal(R)
    if tails == 't3':
        eps = rng.standard_t(3, (R, Tb, N)) / np.sqrt(3.0)
    else:
        eps = rng.standard_normal((R, Tb, N))
    gam = np.zeros((R, Tb, N))
    if delta0: gam[:, Wmax + t1:, G0] = delta0
    if system_shift: gam[:, Wmax + t1:, :] = system_shift * lam[:, 0, None, :]
    if oneoff:
        xi[:, Wmax + 40] = 5.0; eps[:, Wmax + 40, G0[0]] = 10.0
    xlag = np.concatenate([np.zeros((R, 1, N)), x[:, :-1]], 1)
    Y = a + beta * xlag + gam + lam * xi[:, :, None] + eps
    # conditional mean given F_{t-h}
    xi_pred = np.zeros((R, Tb))
    xi_pred[:, h:] = rho_xi ** h * xi[:, :-h]
    if h == 1:
        cm = a + beta * xlag + gam + lam * xi_pred[:, :, None]
        xreg = xlag                                 # regressor used by the forecaster for quarter t
    else:                                           # x_{t-1} not yet seen: use its forecast phi^(h-1) x_{t-h}
        xh = np.concatenate([np.zeros((R, h, N)), x[:, :-h]], 1)
        cm = a + beta * phi ** (h - 1) * xh + gam + lam * xi_pred[:, :, None]
        xreg = phi ** (h - 1) * xh
    # rolling fixed-effects OLS forecaster, re-estimated each quarter on quarters [t-h-W+1, t-h]
    M = np.full((R, Tb, N), np.nan)
    for t in range(W + h + 1, Tb):
        lo, hi = t - h - W + 1, t - h + 1
        yy = Y[:, lo:hi]; xx = xlag[:, lo:hi]       # the fitted relation is Y_s on x_{s-1}
        yd = yy - yy.mean(1, keepdims=True); xd = xx - xx.mean(1, keepdims=True)
        bh = (xd * yd).sum((1, 2)) / (xd * xd).sum((1, 2))
        ah = yy.mean(1) - bh[:, None] * xx.mean(1)
        M[:, t] = ah + bh[:, None] * xreg[:, t]
    sl = slice(Wmax, Wmax + T)
    E = (Y - M)[:, sl]; MU = (cm - M)[:, sl]; Yo = Y[:, sl]
    if miss:
        E = np.where(rng.random(E.shape) < miss, np.nan, E)
    return E, MU, Yo


def nanmean_mask(A, mask):
    return np.nanmean(A[:, :, mask], 2)


def idio_variance(E, span=16):
    R, T, N = E.shape
    sysE = np.nanmean(E, 2)
    resid = np.empty_like(E)
    for i in range(N):
        ei = np.where(np.isnan(E[:, :, i]), sysE, E[:, :, i])
        l = np.nan_to_num(ols_slope_predictable(ei, sysE), nan=1.0)
        resid[:, :, i] = E[:, :, i] - l * sysE
    cs = np.nanvar(resid, axis=2, ddof=1)
    out = np.full((R, T), np.nan)
    for t in range(6, T):
        out[:, t] = np.median(cs[:, max(3, t - span):t], 1)
    return out


def contrasts(E, MU, kind, sig2=None):
    """Per prespecified group: (X, m, v).  'rel': leave-group-out factor-adjusted contrast with the
    cross-sectional variance proxy; 'abs' and 'naive': group mean (variance set later)."""
    out = []
    nobs = (~np.isnan(E)).astype(float)
    for g in groups:
        mask = np.zeros(N, bool); mask[g] = True
        obs_g = ~np.isnan(E[:, :, mask])
        eg = nanmean_mask(E, mask)
        mg = np.where(obs_g, MU[:, :, mask], 0).sum(2) / np.maximum(obs_g.sum(2), 1)   # target over the SAME observed banks
        if kind != 'rel':
            out.append((eg, mg, None)); continue
        obs_r = ~np.isnan(E[:, :, ~mask])
        er = nanmean_mask(E, ~mask)
        mr = np.where(obs_r, MU[:, :, ~mask], 0).sum(2) / np.maximum(obs_r.sum(2), 1)
        b = np.nan_to_num(ols_slope_predictable(eg, er), nan=1.0)
        kg = nobs[:, :, mask].sum(2); kr = nobs[:, :, ~mask].sum(2)
        v = 1.25 * sig2 * (1.0 / kg + b ** 2 / kr)
        out.append((eg - b * er, mg - b * mr, v))
    return out


def scan(X, v, m, logthr, rho, quarters, Lmin=2, Lmax=12):
    """Window scan restricted to the given monitoring quarters (all, or one parity class when h=2)."""
    Rr = X.shape[0]
    Xs, vs, ms = X[:, quarters], np.nan_to_num(v[:, quarters]), m[:, quarters]
    cX = np.concatenate([np.zeros((Rr, 1)), np.cumsum(Xs, 1)], 1)
    cv = np.concatenate([np.zeros((Rr, 1)), np.cumsum(vs, 1)], 1)
    cm = np.concatenate([np.zeros((Rr, 1)), np.cumsum(ms, 1)], 1)
    first = np.full(Rr, np.inf); false_any = np.zeros(Rr, bool)
    n = len(quarters)
    for j in range(Lmin - 1, n):
        for L in range(Lmin, Lmax + 1):
            a1 = j - L + 1
            if a1 < 0: break
            mX = (cX[:, j + 1] - cX[:, a1]) / L; V = (cv[:, j + 1] - cv[:, a1]) / L ** 2; mm = (cm[:, j + 1] - cm[:, a1]) / L
            c = log_e_halfnormal(mX - tau, V, rho) >= logthr
            false_any |= c & (mm <= tau)
            nc = c & np.isinf(first); first[nc] = quarters[j]
    return first, false_any


def monitor(E, MU, kind, h=1):
    sig2 = idio_variance(E) if kind == 'rel' else None
    cons = contrasts(E, MU, kind, sig2)
    parts = [np.arange(t0, T)] if h == 1 else [np.arange(t0, T, 2), np.arange(t0 + 1, T, 2)]
    nw = sum(n_windows(len(p), 0) for p in parts)
    logthr = log(NG * nw / alpha)
    firsts, falses = [], []
    for g, (X, m, v) in enumerate(cons):
        if kind == 'naive':
            v = np.stack([predictable_var(np.nan_to_num(E[:, :, i]), t0) for i in groups[g]], 2).mean(2) / K
        elif kind == 'abs':
            v = predictable_var(X, t0)
        Xc = clip_upper(X, v)
        rho = np.nanmedian(v[:, t0]) / 100
        f_g = np.full(E.shape[0], np.inf); fa = np.zeros(E.shape[0], bool)
        for q in parts:
            f, fl = scan(Xc, v, m, logthr, rho, q)
            f_g = np.minimum(f_g, f); fa |= fl
        firsts.append(f_g); falses.append(fa)
    return firsts[0], np.any(falses, 0), np.min(firsts, 0), cons


def risk_level_flag(Y):
    """Comparator that monitors the outcome LEVEL, not calibration: the same factor-adjusted peer-group
    contrast applied to Y itself, measured against its burn-in average (quarters 8..23), certifying a rise
    of more than tau.  It answers 'did this group's risk rise?', not 'is the model under-predicting it?'."""
    sig2 = idio_variance(Y)
    cons = contrasts(Y, np.zeros_like(Y), 'rel', sig2)
    logthr = log(NG * n_windows(T - t0, 0) / alpha)
    firsts = []
    for X, _, v in cons:
        X = X - X[:, 8:t0].mean(1, keepdims=True)
        vv = v * (1 + 1 / (t0 - 8))
        rho = np.nanmedian(vv[:, t0]) / 100
        f, _ = scan(clip_upper(X, vv), vv, np.zeros_like(X), logthr, rho, np.arange(t0, T))
        firsts.append(f)
    return firsts[0], np.min(firsts, 0)


def episode(MUrel, start=t1):
    """End of the first run of quarters >= start with exact relative target > tau (per replicate)."""
    above = MUrel[:, start:] > tau
    end = np.full(MUrel.shape[0], start - 1)
    for r in range(MUrel.shape[0]):
        j = 0
        while j < above.shape[1] and above[r, j]: j += 1
        end[r] = start + j - 1
    return end


def info_terms(MUrel, end, v_true):
    """Info = sum over the episode of (b_s - tau)^2 / v; harm h = sum (b_s - tau); peak delta."""
    R_ = MUrel.shape[0]
    Info = np.zeros(R_); harm = np.zeros(R_); peak = np.zeros(R_); best_window = np.zeros(R_)
    for r in range(R_):
        if end[r] < t1: continue
        d = MUrel[r, t1:end[r] + 1] - tau
        Info[r] = (d ** 2).sum() / v_true; harm[r] = d.sum(); peak[r] = d.max() + tau
        c = np.concatenate([[0], np.cumsum(d)])
        best_window[r] = max((c[j] - c[i]) ** 2 / ((j - i) * v_true) for i in range(len(d)) for j in range(i + 1, min(len(d), i + 12) + 1))
    return Info, harm, peak, best_window


def summarize(first, false_any, onset, end=None):
    det = np.isfinite(first) & (first >= onset)
    out = dict(false=float(false_any.mean()), detect=float(det.mean()),
               delay=float(np.median(first[det] - onset + 1)) if det.any() else None)
    if end is not None:
        out['before_end'] = float((det & (first <= end)).mean())
    return out


if __name__ == '__main__':
    rng = np.random.default_rng(SEED)
    res = {'config': dict(N=N, K=K, NG=NG, T=T, t0=t0, t1=t1, alpha=alpha, tau=tau, phi=phi, beta=beta, reps=R, seed=SEED)}
    print(f"Design B: N={N}, {NG} groups of {K}, T={T}, monitoring from {t0}, change at {t1}, tau={tau}, alpha={alpha}, reps={R}")
    cases = [
        ('B1 stable mechanism (W=8)', dict(W=8)),
        ('B2 risk rises via observed driver, model adapts (W=8)', dict(W=8, driver_shift=1.5)),
        ('B3 unobserved group shift 1.5, slow learner (W=20)', dict(W=20, delta0=1.5)),
        ('B3 unobserved group shift 1.5, W=8', dict(W=8, delta0=1.5)),
        ('B3 unobserved group shift 1.5, fast learner (W=4)', dict(W=4, delta0=1.5)),
        ('B4 = B3(W=8) + AR(1) common shock rho=0.5', dict(W=8, delta0=1.5, rho_xi=0.5)),
        ('B4 = B3(W=8) + t3 heavy tails', dict(W=8, delta0=1.5, tails='t3')),
        ('B4 = B3(W=8) + 10% missing reports', dict(W=8, delta0=1.5, miss=0.10)),
        ('B4 = B3(W=8) + 2-quarter horizon (interleaved monitor)', dict(W=8, delta0=1.5, h=2)),
        ('B1t null + t3 tails + AR shock + 10% missing (W=8)', dict(W=8, rho_xi=0.5, tails='t3', miss=0.10)),
        ('B5 system-wide unobserved shift 1.5 (W=20)', dict(W=20, system_shift=1.5)),
        ('B6 one-off large losses, no persistent change (W=8)', dict(W=8, oneoff=True)),
    ]
    table = {}
    for name, kw in cases:
        E, MU, Y = simulate(rng, **kw)
        h = kw.get('h', 1)
        row = {}
        rel = monitor(E, MU, 'rel', h)
        MUrel = rel[3][0][1]
        end = episode(MUrel) if (kw.get('delta0') or kw.get('system_shift')) else None
        if end is not None:
            row['_episode_quarters_median'] = float(np.median(end - t1 + 1))
        row['_frac_reps_group0_target_above_tau_pre_change'] = float((MUrel[:, t0:t1] > tau).any(1).mean())
        for kind, label in [('rel', 'group relative, factor-adjusted (proposed)'), ('abs', 'group mean, absolute target'),
                            ('naive', 'group mean, independence variance (naive)')]:
            out = rel if kind == 'rel' else monitor(E, MU, kind, h)
            row[label] = summarize(out[0], out[1], t1, end)
        f0, fany = risk_level_flag(Y)
        row['risk-level monitor (flags rising Y)'] = dict(flag_group0=float(np.isfinite(f0).mean()), flag_any=float(np.isfinite(fany).mean()))
        table[name] = row
        print(f"\n{name}")
        for k, v in row.items():
            print(f"   {k:50s} {v}")
    res['cases'] = table

    # harm-information sweep (proposed monitor only)
    sweep = []
    v_true = 1.0 * (1 / K + 1 / (N - K))
    for W in (4, 8, 12, 20):
        for d0 in (0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
            Rs = R
            E, MU, Y = simulate(rng, W=W, delta0=d0)
            first, false_any, _, cons = monitor(E, MU, 'rel')
            MUrel = cons[0][1]
            end = episode(MUrel)
            Info, harm, peak, bw = info_terms(MUrel, end, v_true)
            det = np.isfinite(first) & (first >= t1) & (first <= end)
            sweep.append(dict(W=W, delta0=d0, info=float(np.mean(Info)), info_med=float(np.median(Info)),
                              best_window_info=float(np.mean(bw)), harm=float(np.mean(harm)), peak=float(np.mean(peak)),
                              harm_bound=float(np.mean((peak - tau) * harm / v_true)), ep_len=float(np.median(end - t1 + 1)),
                              p_before_end=float(det.mean()), false=float(false_any.mean())))
            s = sweep[-1]
            print(f"sweep W={W:2d} delta0={d0:4.2f}  episode={s['ep_len']:.0f}q  Info={s['info']:7.1f}  best-window={s['best_window_info']:7.1f}  "
                  f"(peak-tau)h/v={s['harm_bound']:7.1f}  P(certify before end)={s['p_before_end']:.3f}  false={s['false']:.3f}")
    res['sweep'] = sweep
    res['logthr'] = log(NG * n_windows(T - t0, 0) / alpha)
    json.dump(res, open('../results/out_bank_designB.json', 'w'), indent=1)
