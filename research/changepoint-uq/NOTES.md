# Counting diversification breakdowns: assessment of a change-point uncertainty project

Notes for the first brief, "Research brief for evaluating a financial change-point project". It concerns uncertainty quantification for the number of change points (Chen, Jia, Wang & Zou, AAAI 2024) applied to residual-correlation risk.
- The full write-up is `report/index.html` (also published privately at https://claude.ai/artifact/J3PjeCCkNZNR136bh421S7).
- All results are simulated.

## Decisions

- **Paper: narrow.**
  - Stop the jump-count version ($K_\delta$).
  - Continue with the excursion count $N_{\delta,\eta}$ only if a go/no-go run on real data certifies at least one episode at a resolution of 250 days or less.
- **Quantum: drop.**
  - At $p=49$, exact MILP certifies the optimum in 0.1–25 s, and local search is within $2\cdot10^{-4}$ against a noise floor of 0.08–0.15.
  - Validity needs *upper* bounds, which heuristic and quantum samplers do not supply.

## Key points

- **The jump count $K_\delta$ is not a property of the correlation path.**
  - Refine a gradual drift into small steps and the count goes to zero.
  - Proposition 1 (Le Cam two-point): "one 0.12 jump" and "two 0.06 jumps $m$ days apart" differ only on the $m$ middle days. Any valid lower bound for $K_\delta$ therefore needs a minimum-spacing assumption that the data cannot verify.
  - Even the oracle test has power 0.27 at $m=20$ (`code/lecam.py`).
- **Replacement target: the excursion count $N_{\delta,\eta}(w)$.**
  - Definition: the number of times the largest $k$-group elevation of residual correlation over a fixed reference rises above $\delta$, after having been at or below $\delta-\eta$, at a block resolution of $w$ days.
- **Procedure CERT.**
  - Certify each block as "above $\delta$" or "below $\delta-\eta$" against one simultaneous bootstrap critical value, then count alternations.
  - Theorem 1: $P(L>N)\le\alpha+\varepsilon_T$, with no spacing or piecewise-constancy assumption.
  - The first unresolved step (⋆) is a Gaussian approximation for the supremum of $k$-subset averages of correlation-difference matrices.
- **The binding constraint is sample size per block, not computation.**
  - At $p=49$ and $k=8$, a quarterly block needs an elevation of about 0.31 to certify above $\delta=0.10$, or 0.38 with valid poly-time calibration.
  - Heuristic sup-calibration under-covers (0.085 against nominal 0.05). Valid upper-bound calibration roughly halves power.
- **Existing methods.**
  - Segment-then-test certifies a non-existent qualifying jump with probability up to 0.73 (`code/window_overcount.py`).
  - Confidence-set-then-minimise returns 0 for $K_\delta$.
  - fvarseg and WBSIP target a different object or guarantee (`code/repro.R`).

## Code (`code/`) and outputs (`results/`)

| Script | Purpose |
|---|---|
| `lecam.py` | Two-point bound and oracle power (Proposition 1) |
| `window_overcount.py` | Approach 1 (segment, then test) over-certifies |
| `dks.py`, `dks_bench.py` | Exact, relaxed and heuristic solvers for the densest-$k$-subgraph-type group search; optimisation error against statistical error |
| `calib.py` | Calibration with approximate group search: validity and power |
| `noisefloor.py` | Null quantile of the group-search maximum |
| `cases.py` | Four data-generating cases plus CERT. Writes one replicate per case to `../data/` (not committed; regenerate with `python3 cases.py`) |
| `repro.R` | fvarseg README example, and `fvar.seg` / `WBSIP.cov` on the four cases. Needs `fvarseg` (github.com/haeran-cho/fvarseg) and the `changepoints` 1.1.0 R sources in `../changepoints_src/R` (not committed) |
| `fill.py` | Inserts `results/out_cases.txt` and `results/out_repro2.txt` into a page template that has `%%...%%` placeholders. The committed `report/index.html` is already filled |
