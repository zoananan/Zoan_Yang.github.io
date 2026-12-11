"""Curves for the harm-information chart: the impossibility bound p*(I) with kl(p*||alpha) = I/2, and the
Gaussian approximation for the window scan, P ~ Phi(sqrt((8/9) I / 1.25) - sqrt(c)), where
c = 2 log(m |W| / alpha) + log(1 + 100/8) - 2 log 2 (half-normal mixture threshold, best window ~8 quarters).
Reads ../results/out_bank_designB.json (the sweep) and writes ../results/chart_data.json.
Usage (from this folder): python3 chart_data.py
"""
import json
from math import log
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from monitor import n_windows

alpha, groups = 0.05, 10
nw = n_windows(40, 0)                       # 40 monitored quarters, windows of 2..12 quarters
thr = log(groups * nw / alpha)


def kl(p, q):
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def pstar(I):
    f = lambda p: kl(p, alpha) - I / 2
    return 1.0 if f(1 - 1e-12) < 0 else brentq(f, alpha + 1e-12, 1 - 1e-12)


Is = np.exp(np.linspace(np.log(0.3), np.log(1500), 80))
c = 2 * thr + np.log(1 + 100 / 8) - 2 * np.log(2)
curve = [dict(I=round(float(I), 3), lb=round(pstar(I), 4),
              ach=round(float(norm.cdf(np.sqrt(8 / 9 * I / 1.25) - np.sqrt(c))), 4)) for I in Is]
B = json.load(open('../results/out_bank_designB.json'))
pts = [dict(W=s['W'], d=s['delta0'], I=round(s['info'], 2), p=s['p_before_end'], ep=s['ep_len'],
            bw=round(s['best_window_info'], 2), hb=round(s['harm_bound'], 2)) for s in B['sweep']]
json.dump(dict(curve=curve, pts=pts, logthr=thr, nw=nw, c=c), open('../results/chart_data.json', 'w'))
print(f"windows per group {nw}, log threshold {thr:.2f}, predicted 50% point I = {1.25 * c / (8 / 9):.1f}")
