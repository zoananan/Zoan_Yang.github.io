"""Two-point (Le Cam) analysis: one qualifying jump vs two sub-threshold jumps.

Known group S of size k, Gaussian, independent days, unit variances.
H0 (K_delta = 0): rho0 -> rho0+a (at tau) -> rho0+2a (at tau+m), a < delta < 2a.
H1 (K_delta = 1): rho0 -> rho0+2a at tau.
The two laws differ ONLY on the m intermediate days (corr rho0+a vs rho0+2a),
so for any lower bound L with P_H0(L >= 1) <= alpha:
    P_H1(L >= 1) <= alpha + TV(P0^m, P1^m) <= alpha + sqrt(1 - BC^(2m)),
BC = Bhattacharyya coefficient of the one-day laws. We also report the exact
oracle Neyman-Pearson power (simulated), which no procedure can beat.
Usage: python3 lecam.py   (seed fixed below)
"""
import numpy as np

SEED = 20261210
rho0, a, alpha = 0.05, 0.06, 0.05


def equi(k, r):
    return (1 - r) * np.eye(k) + r * np.ones((k, k))


def one_day(k):
    S0, S1 = equi(k, rho0 + a), equi(k, rho0 + 2 * a)
    _, ld0 = np.linalg.slogdet(S0); _, ld1 = np.linalg.slogdet(S1)
    _, ldm = np.linalg.slogdet((S0 + S1) / 2)
    bc = np.exp(0.25 * ld0 + 0.25 * ld1 - 0.5 * ldm)
    kl = 0.5 * (np.trace(np.linalg.solve(S1, S0)) - k + ld1 - ld0)
    return S0, S1, bc, kl


def np_power(k, m, reps, rng):
    """Oracle LRT of H0 vs H1 using the m intermediate days (all else is identical)."""
    S0, S1, _, _ = one_day(k)
    P0, P1 = np.linalg.inv(S0), np.linalg.inv(S1)
    _, ld0 = np.linalg.slogdet(S0); _, ld1 = np.linalg.slogdet(S1)
    D = P0 - P1

    def llr(S):  # log f1/f0 summed over m days
        X = rng.multivariate_normal(np.zeros(k), S, size=(reps, m))
        q = np.einsum('rmi,ij,rmj->r', X, D, X)
        return 0.5 * q - 0.5 * m * (ld1 - ld0)

    l0, l1 = llr(S0), llr(S1)
    crit = np.quantile(l0, 1 - alpha)
    return np.mean(l1 > crit)


if __name__ == '__main__':
    rng = np.random.default_rng(SEED)
    print(f"rho0={rho0}, a={a} (two jumps of a vs one jump of 2a={2*a}), delta=0.10, alpha={alpha}, seed={SEED}")
    print(f"{'k':>3} {'KL/day':>8} {'m*':>6} | " + " ".join(f"m={m:<4d}" for m in (5, 10, 20, 40, 80, 160, 320)))
    for k in (2, 5, 10, 20, 49):
        _, _, bc, kl = one_day(k)
        ub = [min(1.0, alpha + np.sqrt(1 - bc ** (2 * m))) for m in (5, 10, 20, 40, 80, 160, 320)]
        mstar = int(np.ceil(1 / kl))
        print(f"{k:>3} {kl:8.4f} {mstar:6d} | " + " ".join(f"{u:6.2f}" for u in ub) + "   <- upper bound on power")
        pw = [np_power(k, m, 4000, rng) for m in (5, 10, 20, 40, 80, 160, 320)]
        print(f"{'':>3} {'':>8} {'':>6} | " + " ".join(f"{u:6.2f}" for u in pw) + "   <- oracle NP power (known group, dates, levels)")
