"""Anytime-valid certification of persistent forecast underestimation (core routines).

Every procedure here is a window scan of e-values on a contrast series X_t = c_t' e_t, where e_t are
forecast errors and the weights c_t are PREDICTABLE (built from data before t).  For a window (a, b]
and fixed lambda >= 0, exp(lambda*sum(X - tau) - lambda^2 * sum(v)/2) is bounded on the null event
{window-average of E[X_s|F_{s-1}] <= tau} by a nonnegative supermartingale, provided v_s is a
predictable upper bound on the conditional variance proxy (conditionally sub-Gaussian contrasts).
A one-sided (half-normal) mixture over lambda with a fixed scale rho is used, and a union bound over
units x windows gives P(any false certification up to T) <= alpha.
"""
import numpy as np
from scipy.stats import norm


def log_e_halfnormal(S, V, rho):
    """log of int_0^inf exp(l S - l^2 V/2) dN+(0, 1/rho)(l): S = sum(X - tau), V = sum(v)."""
    s = V + rho
    return np.log(2.0) + 0.5 * np.log(rho / s) + S ** 2 / (2 * s) + norm.logcdf(S / np.sqrt(s))


def predictable_var(X, t0, span=40, trim=0.10, conf=0.05):
    """Predictable, conservative variance proxy v_t for X_t, from data strictly before t:
    half squared first differences (insensitive to level shifts) over an expanding window (<= span),
    largest 10% trimmed (insensitive to isolated outliers), rescaled to be unbiased under Gaussianity,
    then multiplied by an upper-confidence factor n_eff / chi2_{n_eff}(conf)."""
    from scipy.stats import chi2
    R, T = X.shape
    v = np.full((R, T), np.nan)
    D2 = np.diff(X, axis=1) ** 2 / 2
    c_trim = 0.623                               # E[Z^2 | Z^2 <= q_0.90] for Z ~ N(0,1)
    for t in range(6, T):
        lo = max(0, t - 1 - span)
        d = np.sort(D2[:, lo:t - 1], 1)
        n = d.shape[1]; keep = max(1, int(np.floor(n * (1 - trim))))
        est = d[:, :keep].mean(1) / c_trim
        neff = max(2.0, 0.6 * n)
        v[:, t] = est * neff / chi2.ppf(conf, neff)
    return v


def clip_upper(X, v, k=5.0):
    """One-sided predictable clipping X' = min(X, median of past X + k sqrt(v)).  E[X'|F] <= E[X|F], so
    certifying mean(X') > tau implies mean(X) > tau: validity is kept and one-off large losses are capped."""
    R, T = X.shape
    Xc = X.copy()
    for t in range(6, T):
        c = np.median(X[:, :t], 1) + k * np.sqrt(v[:, t])
        Xc[:, t] = np.minimum(X[:, t], c)
    return Xc


def window_scan(X, v, m, tau, t0, logthr, rho, Lmin=2, Lmax=12, ref=None):
    """Scan all windows (a, b] with t0 <= a+1, Lmin <= b-a <= Lmax, in time order.
    X, v, m: R x T (contrast, predictable variance proxy, exact target mean of the contrast).
    ref: optional (r0, r1) reference block -> history-relative target  mean_W - mean_ref.
    Returns dict: first certification time (inf if none), its window, any false certification,
    and a boolean array cert_any[R, T] (some window ending at b certified)."""
    R, T = X.shape
    cX = np.concatenate([np.zeros((R, 1)), np.cumsum(X, 1)], 1)
    cv = np.concatenate([np.zeros((R, 1)), np.cumsum(np.nan_to_num(v), 1)], 1)
    cm = np.concatenate([np.zeros((R, 1)), np.cumsum(m, 1)], 1)
    if ref is not None:
        r0, r1 = ref; nr = r1 - r0
        refX = (cX[:, r1] - cX[:, r0]) / nr; refV = (cv[:, r1] - cv[:, r0]) / nr ** 2; refm = (cm[:, r1] - cm[:, r0]) / nr
    first = np.full(R, np.inf); firstL = np.zeros(R)
    false_any = np.zeros(R, bool); cert_any = np.zeros((R, T), bool)
    for b in range(t0 + Lmin - 1, T):          # window ends at quarter b (inclusive), a+1 = b-L+1
        for L in range(Lmin, Lmax + 1):
            a1 = b - L + 1
            if a1 < t0: break
            mX = (cX[:, b + 1] - cX[:, a1]) / L; V = (cv[:, b + 1] - cv[:, a1]) / L ** 2; mm = (cm[:, b + 1] - cm[:, a1]) / L
            if ref is not None:
                mX, V, mm = mX - refX, V + refV, mm - refm
            le = log_e_halfnormal(mX - tau, V, rho)      # statistic on the mean scale (V scaled accordingly)
            c = le >= logthr
            false_any |= c & (mm <= tau)
            cert_any[:, b] |= c
            newc = c & np.isinf(first)
            first[newc] = b; firstL[newc] = L
    return dict(first=first, firstL=firstL, false_any=false_any, cert_any=cert_any)


def n_windows(T, t0, Lmin=2, Lmax=12):
    return sum(1 for b in range(t0 + Lmin - 1, T) for L in range(Lmin, Lmax + 1) if b - L + 1 >= t0)


def ols_slope_predictable(y, x, start=3):
    """slope_t = OLS slope of y_s on x_s (with intercept) over s < t; R x T -> R x T (nan before start)."""
    R, T = y.shape
    out = np.full((R, T), np.nan)
    Sx = np.cumsum(x, 1); Sy = np.cumsum(y, 1); Sxx = np.cumsum(x * x, 1); Sxy = np.cumsum(x * y, 1)
    for t in range(start, T):
        n = t
        mx, my = Sx[:, t - 1] / n, Sy[:, t - 1] / n
        cxx = Sxx[:, t - 1] / n - mx ** 2; cxy = Sxy[:, t - 1] / n - mx * my
        out[:, t] = cxy / np.maximum(cxx, 1e-12)
    return out


def idio_variance(E, span=16):
    """Predictable cross-sectional estimate of the idiosyncratic variance: at each past quarter s, the
    cross-sectional variance of e_{i,s} - lhat_{i,s} * ebar_s (lhat: predictable per-bank slope on the
    system mean); v_t = median over the last `span` quarters before t.  Uses ~N degrees of freedom per
    quarter, so no time-series confidence inflation is needed."""
    R, T, N = E.shape
    sysE = E.mean(2)
    resid = np.empty_like(E)
    for i in range(N):
        l = np.nan_to_num(ols_slope_predictable(E[:, :, i], sysE), nan=1.0)
        resid[:, :, i] = E[:, :, i] - l * sysE
    cs = resid.var(axis=2, ddof=1)
    out = np.full((R, T), np.nan)
    for t in range(6, T):
        out[:, t] = np.median(cs[:, max(3, t - span):t], 1)
    return out


def group_contrasts(E, MU, groups, kind, sig2=None):
    """Contrast series for each prespecified group g (list of index arrays): returns (X, m, v).
    kind 'abs'  : X = mean_{i in g} e_i                         target mean_g mu;  v from the time series
    kind 'rel'  : X = mean_g e - b_g,t * mean_{rest} e          target mean_g mu - b * mean_rest mu
                  (leave-group-out system average; b_g,t predictable OLS slope on past quarters);
                  v = 1.25 * sig2_t * (1/k + b^2/(N-k)), sig2_t the cross-sectional idiosyncratic variance."""
    out = []
    N = E.shape[2]
    for g in groups:
        mask = np.zeros(N, bool); mask[g] = True
        eg, mg = E[:, :, mask].mean(2), MU[:, :, mask].mean(2)
        if kind == 'abs':
            out.append((eg, mg, None))
        else:
            er, mr = E[:, :, ~mask].mean(2), MU[:, :, ~mask].mean(2)
            b = np.nan_to_num(ols_slope_predictable(eg, er), nan=1.0)
            k = mask.sum()
            v = 1.25 * sig2 * (1.0 / k + b ** 2 / (N - k))
            out.append((eg - b * er, mg - b * mr, v))
    return out
