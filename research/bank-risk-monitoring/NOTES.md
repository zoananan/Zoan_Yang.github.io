# Persistent underestimation by an adaptive early-warning model: research framework

Working notes for the brief "Finding a substantive statistical contribution in bank supervisory risk monitoring".
Report page: `report/index.html` (also published privately at https://claude.ai/artifact/Ah54FeYMfejPQ1CJuZbJgF).
Everything below is simulated or theoretical. **No real bank data has been processed yet.**

## Decision: narrow

- **Target**: the bias of a *prespecified peer group* of banks *relative to the system-wide miss*, averaged over a window, above a tolerance.
- **Procedure**: a reduction. It applies existing e-process machinery (E-backtesting, e-detectors) to a predictable contrast, so the procedure itself is not novel.
- **Publishable theory (candidate)**:
  - Theorem C, a harm–information limit on detection *before an adaptive forecaster corrects itself*, with matching achievability.
  - Theorem A′, validity with a cross-sectionally estimated scale.
- **Data**: the route is complete on paper (FDIC BankFind, FFIEC CDR, NY Fed, UBPR, Failing Banks replication files). It is unverified because the hosts were blocked in the session that wrote this.

## 1. Question and target

**Question.** When a supervisory early-warning model is re-estimated every quarter, is there anytime-valid evidence that, over some recent stretch of quarters, it has under-predicted the expected losses of a prespecified peer group of banks by more than a tolerance? The excess must go beyond the group's share of any system-wide miss, and the evidence must arrive early enough for review while the miss is still under way.

**Definition.**
Let $\mathcal F_t$ be everything reported by the filing deadline of quarter $t$. The forecast satisfies $\widehat m_{i,t}\in\mathcal F_{t-h}$.

$$\mu_{i,t}=\mathbb E[Y_{i,t}\mid\mathcal F_{t-h}]-\widehat m_{i,t},\qquad e_{i,t}=\mu_{i,t}+u_{i,t},\quad \mathbb E[u_{i,t}\mid\mathcal F_{t-h}]=0.$$

The peer groups $G_1,\dots,G_m$ are fixed at the monitoring start $t_0$. The exposure $\beta_{g,t}\in\mathcal F_{t-1}$ is the past OLS slope of $\bar e_g$ on $\bar e_{-g}$, where $-g$ denotes the rest of the system. Then

$$\theta_{g,t}=\bar\mu_{g,t}-\beta_{g,t}\bar\mu_{-g,t},\qquad \Theta_g(a,b]=\tfrac1{b-a}\textstyle\sum_{t=a+1}^b\theta_{g,t},\qquad H_{g,(a,b]}:\Theta_g(a,b]\le\tau .$$

- Windows have length $2\le b-a\le 12$, so persistence means at least two quarters.
- The error criterion, matched across all methods, is $\Pr(\text{any certified }(g,(a,b])\text{ has }\Theta\le\tau\text{ by }T)\le\alpha$.
- Under squared loss, $H$ fails exactly when a challenger $\widehat m+2\tau$ beats the deployed model on that window. This is Jia's model-comparison reading.

**Targets and the action each informs.**

| Target | Action it informs | Limitation |
|---|---|---|
| Relative bias (primary) | Review this peer group and the model segment that serves it | Cannot see a system-wide miss |
| Absolute system bias | Recalibrate the model as a whole; reported separately | Works only at the time-series rate (Theorem B) |
| History-relative bias: $\Theta_g(a,b]-\Theta_g(R)>\tau$ | Separates new deterioration from old miscalibration | Reference uncertainty caps information at $n_R(\Delta-\tau)^2/v$ |

**Three situations.**

| Situation | What happens | Report | Simulation result |
|---|---|---|---|
| Risk rises, model adapts | $\mu\approx0$ | Nothing; a risk-level monitor flags it | B2: monitor 0%, risk-level flag 100% |
| Risk rises, model adapts too slowly | Bias $\delta(1-s/W)$ above $\tau$ for about $W(1-\tau/\delta)$ quarters | Certified group, window and excess | B3: 100% / 99.7% / 50% for $W$ = 20 / 8 / 4 |
| Isolated large loss | $\mu=0$ | Nothing | A7, B6: 0 false certifications |
| System-wide miss $\propto\lambda_i$ | Relative target $\approx0$ | Left to the separate absolute monitor | A8, B5 |

**Counts are kept separate.**
- **Episode count:** maximal runs of $\theta>\tau$. Both boundaries are scored by alternating certificates: above $\tau$, then below a recovery tolerance $\tau'<\tau$.
- **Affected-group count:** a lower bound via e-closed testing (Corollary E).
- **Affected-bank count:** not identified by group contrasts.
- **Change points of $Y$:** not a target, because an adaptive model absorbs them.

## 2. Comparison with the closest methods

| Method | What it does | Verdict here |
|---|---|---|
| Chen, Jia, Wang & Zou (AAAI 2024) | Offline; independent data; $P(\hat K_{CV}-K_n>U)\le\alpha+o(1)$ | Counts changes in the outcome (identifiability); offline (delay); independence fails under common shocks (validity) |
| TUNE | Offline inference after detection | Delay; wrong target |
| E-backtesting (Wang, Wang & Ziegel) | Anytime-valid one-sided risk-forecast backtests | **Reduction** for the absolute target; per bank, power is too low |
| Giacomini & White | Rolling estimation allowed; asymptotic; fixed sample | Delay; weak power for short episodes |
| Henzi & Ziegel; Arnold, Henzi & Ziegel | Single-stream e-values | No pooling across banks (power) |
| Cho et al. (fvarseg) | Offline factor-adjusted segmentation | Delay; wrong target. Factor adjustment is borrowed |
| Dandapanthula & Ramdas | Multi-stream e-detectors, valid under dependence | Per-stream, so the signal is split (power, delay) |
| Katsevich & Ramdas | Simultaneous FDP bounds | A tool for counts, not for detection |
| Pooled detectors assuming independence | Sum of per-stream evidence | Validity fails: 7–69% false certifications in simulation |
| E-detectors (Shin, Ramdas & Rinaldo) | Mixture over start times | The restart device; the window scan is its finite-horizon form |
| Transient change detection (Zou, Fellouris & Veeravalli 2019) | Asymptotic optimality for changes that pass | **Closest prior art for Theorem C** |

**Worked counterexample (A3, 400 runs).** Setup: 200 banks, $\sigma_\xi=\sigma=1$, group bias 0.75 against $\tau=0.25$ from quarter 24.

| Procedure | Detected | False certifications | Shortfall |
|---|---|---|---|
| (a) Per-bank e-detectors, Bonferroni | 0% (0.3% factor-adjusted) | ≤ 1.8% | Power |
| (b) Group-average e-backtest | 0% | 0% | Power: capped at the time-series rate |
| (c) Pooled with an independence variance | 85% | 32.8% (A1), 68.5% (A2) | Validity |
| (d) Relative contrast | 99.8%, median delay 8 quarters | 0% | — |

Information bookkeeping explains (a), (b) and (d):
- (a) Per bank, a 12-quarter window carries information 3, against 28.2 needed.
- (b) For the group average, the common shock caps information at ≈0.24 per quarter.
- (d) The relative contrast carries 4.5 per quarter and needs 22.2.

## 3. Candidate theorems

**Model class.** $e_{i,t}=\mu_{i,t}+\lambda_i\xi_t+\varepsilon_{i,t}$, with $\mu$ predictable and $(\xi_t,\varepsilon_{\cdot,t})$ conditionally mean zero. Loadings are bounded and $\varepsilon$ is weakly dependent. Nothing is assumed about the forecaster's quality, which is the analogue of Jia's Condition (6).

**Theorem A (validity).** *Status: known lemmas plus a direct adaptation.*
- Statement: with a predictable variance-proxy bound $v_t$ (or a Bennett-type proxy after one-sided clipping), the window scan at threshold $\log(m|\mathcal W|/\alpha)$ controls false certification at $\alpha$. This holds for any adaptive forecaster and any dependence across groups.
- Proof outline: the random-target supermartingale, then a half-normal mixture, Markov's inequality and a union bound. Clipping is valid because $E[\min(X,c)|\mathcal F]\le E[X|\mathcal F]$.

**Theorem A′ (estimated scale).** *Status: unresolved; the first technical step.*
- Statement: with $\hat v_t$ taken from the cross-section ($N$ degrees of freedom per quarter), false certification is at most $\alpha+o(1)$ as $N,k\to\infty$ with $T$ fixed.
- Needed: a uniform conditional CLT over windows, and control of the loading-mismatch term $(\bar\lambda_g-\hat\beta\bar\lambda_{-g})\xi_t$. That term has variance $O(\sigma^2/(kt))$, which is not negligible early in monitoring.
- The simulations use an inflation factor of 1.25. Exact validity under heavy tails is open, because betting/range bounds lose the $\sqrt k$ gain.

**Theorem B (two rates).** *Status: direct adaptation.*
- (i) Absolute target: power is at most $\alpha+\tfrac12\sqrt{L(\Delta-\tau)^2/(\bar\lambda_g^2\sigma_\xi^2)}$, whatever $k$ and $N$. Proof: the null contains a shift along $\lambda$, whose Mahalanobis length is at most $s^2/\sigma_\xi^2$ by Woodbury; then apply Le Cam's two-point bound.
- (ii) Relative target: information is $(\Delta-\tau)^2/\{\sigma^2(1/k+\beta^2/(N-k))\}$ per quarter, and the scan attains it up to the multiplicity log.
- This is the analogue of alpha versus risk premium in large-N factor pricing tests (Pesaran & Yamagata).

**Theorem C (harm–information limit; the core claim).**
Setup: let $E=\{s:\theta_s>\tau\}$ be the episode, $\delta$ the peak, $H=\sum_E(\theta_s-\tau)$ the harm and $I=\sum_E(\theta_s-\tau)^2/v$ the information.
- (i) Lower bound. *Status: known lemmas.* $\Pr(\text{certify within }E)\le p^*(I)$, where $\mathrm{kl}(p^*\|\alpha)=I/2$, and $I\le(\delta-\tau)H/v$. Certainty is impossible below $I=2\log(1/\alpha)\approx6$.
- (ii) The learner fixes the path. *Status: adaptation.*
  - Rolling window $W$: $I\approx W(\delta-\tau)^3/(3\delta v)$.
  - EWMA with rate $\eta$: $I\approx[(\delta^2-\tau^2)/2-2\tau(\delta-\tau)+\tau^2\log(\delta/\tau)]/(\eta v)$.
  - Expanding window with $n_0$ prior quarters: $I\approx n_0[\delta^2-\tau^2-2\tau\delta\log(\delta/\tau)]/v$.
- (iii) Achievability. *Status: adaptation.* The scan succeeds when $\tfrac89 I\ge2\log(m|\mathcal W|/\alpha)(1+\epsilon)$. The factor $8/9$ is the best window's share of a linear decay; the simulations give 0.893.
- Open:
  - a matching lower bound that includes $\log(mT/\alpha)$ for an unknown onset and group (Lai-type);
  - positioning against transient change detection.
- Simulation check: across 36 cells, detection collapses onto a single curve in $I$, with 50% at $I\approx33$–45 (33 predicted).

**Proposition D (group discovery).** *Status: known.*
- Discovering the group adds $\log\binom Nk\approx k\log(eN/k)$ to the threshold, which cancels the pooling gain.
- Simulation A4: detection falls from 99.8% to 0% at excess 0.5, and the delay rises from 2 to 11 quarters at excess 1.5.

**Corollary E (counts).** *Status: direct adaptation of Jia's $\hat K_{\min}$.*
- $E_g=|\mathcal W|^{-1}\sum_w E_{g,w}$ is an e-value for "no episode in $g$".
- Reject "at most $r$ groups are affected" if the mean of the $m-r$ smallest $E_g$ is at least $1/\alpha$.
- Then $\Pr(\hat M_{\min}>M)\le\alpha$.

**What transfers from Jia's paper.**
- Transfers:
  - the count recast as one-sided model-comparison nulls;
  - $\hat K_{\min}$ stepping;
  - no assumption on fitted-model quality;
  - the odd/even split, reused to interleave $h$-step errors (B4: 83% vs 99%, still valid).
- Does not transfer: the Gaussian multiplier bootstrap, which is replaced by e-processes.
- Not used: the width $U$.

**Beyond banking.** Hospitals monitoring a deployed clinical risk model fit the same template: respiratory seasons act as the common shock and hospital types as the groups. Feng et al. cover the single-stream version.

## 4. Simulations

All numbers are in `results/`.

**Design A (transparent): `code/design_a.py`, 400 runs, seed 2026.**
- Setup: $N=200$, ten groups of 20, $T=48$, $t_0=12$, $\tau=0.25$, $\alpha=0.05$. The truth is the $\mu$ array itself.
- Cases:
  - A1: stable.
  - A2: higher risk, forecast correctly.
  - A3: persistent miss in a prespecified group.
  - A4: unknown group.
  - A5: 4-quarter episode.
  - A6: old bias, then worse.
  - A7: one-off large losses.
  - A8: system-wide miss.
- Result: the proposed relative monitor had 0% false certifications in every case.

**Design B (end-to-end): `code/design_b.py`, 300 runs, seed 2027.**
- Model: $Y=a_i+0.8x_{i,t-1}+\gamma_i(t)+\lambda_i\xi_t+\varepsilon$, with a rolling fixed-effects OLS forecaster re-estimated each quarter on the past $W$ quarters only.
- Exact truth: $\mu=a+0.8x_{t-1}+\gamma+\lambda\rho_\xi\xi_{t-1}-\widehat m$.
- Stressors: AR(1) common shock, $t_3$ tails, 10% missing reports, 2-quarter horizon with an interleaved monitor.
- Also: a 36-cell harm–information sweep over $W\in\{4,8,12,20\}$ and $\delta_0\in[0.4,3]$.

**Reproduce** (from `code/`):

```
python3 design_a.py 400 2026
python3 design_b.py 300 2027
python3 chart_data.py
cd ../report && python3 build_report.py
```

## 5. Public data

`code/bank_extract.py` has four subcommands: `fetch`, `build`, `check` and `baseline`.
- **Status:** written and tested on a mock panel only; not run on real data.
- **Mock-panel test:** the YTD-to-quarterly conversion was exact (max error about $10^{-13}$). The quarter after a missing filing is set to missing, and merger quarters are excluded.

| Source | Supplies | Notes |
|---|---|---|
| FDIC BankFind API (`api.fdic.gov/banks`) | financials, institutions (SPECGRP, FED_RSSD), history, failures | Current vintage only, so the analysis is pseudo-real-time; field names to verify on first run |
| FFIEC CDR bulk Call Reports | RIAD4635/4605 (YTD), RCON/RCFD2122 | 2001 onward; regenerated as amendments arrive |
| NY Fed historical Call Report files | Long panel keyed by id_rssd and date | 1959Q4 onward; needed for 1985–92 episodes |
| UBPR | Peer-group definitions | |
| Failing Banks replication (openICPSR) | Sample construction, failure definitions | |
| FRED | Macro drivers | |

**Outcome.** The quarterly net charge-off (NCO) rate is $400\cdot\text{NCO}_q/\overline{\text{loans}}$, with $\text{NCO}_q=\text{YTD}_q-\text{YTD}_{q-1}$ (and $\text{NCO}_q=\text{YTD}_q$ in Q1).

**Baseline forecaster.**
- Regress NCO on its own lag, the noncurrent ratio, the allowance ratio and loan growth, with bank fixed effects, on a rolling 20-quarter window.
- Re-estimate each quarter.
- Pseudo-real-time: final-vintage data and a 30–45 day filing lag.

**Evaluation at fixed review capacity.**
- Each quarter, review a fixed share of banks (say 2%).
- Baseline: the top-$C$ banks by forecast. Augmented: reserve slots for banks in certified groups.
- Outcomes: capture of failures and of top-1% loss quarters, lead time, and calibration after recalibration.

**Candidate episodes** (not yet checked):
- farm and energy banks, 1985–88;
- New England and California real estate, 1989–92;
- construction and CRE lenders, 2007–11.

**Semi-synthetic design.**
- Fit a stable reference model to the real panel.
- Resample residuals by whole quarters, so the common shock and the real entry and exit pattern are preserved.
- Inject multiplicative bias paths into a real peer group.
- Evaluation then concerns the added intervention only.

## 6. Recommendation and evidence bar

**JASA-level claim** requires:
- Theorem C proved with matching bounds that include $\log(mT/\alpha)$, and shown not to follow from transient-detection results;
- Theorem A′ proved;
- lead time or capture gains at fixed review capacity in at least two historical episodes, plus the same estimand working on a second institutional panel.

**Application extension** if only Theorem A plus simulations is achieved, or if Theorem C turns out to be a corollary of existing results.

**Stop if:**
- the first extract shows no peer-group structure in the errors beyond the system component; or
- Theorem C follows from existing bounds and the multiplicity gap cannot be closed.

**Next steps:**
1. Allow the data hosts, then run `fetch`, `build` and `check`.
2. Run the baseline plus monitor on 2001–2012 with specialization × size groups.
3. Prove the unknown-onset lower bound, then Theorem A′.
4. Run the semi-synthetic injections.

**Computation and quantum.** No bottleneck has been measured; Design A runs in minutes on 4 cores.

## Sources

- Chen, Jia, Wang & Zou (AAAI 2024): https://arxiv.org/html/2312.11319v1
- TUNE: https://arxiv.org/abs/2409.15676
- E-backtesting: https://doi.org/10.1287/mnsc.2023.01659 (arXiv 2209.00991)
- Giacomini & White: https://doi.org/10.1111/j.1468-0262.2006.00718.x
- Henzi & Ziegel: https://arxiv.org/abs/2103.08402
- Arnold, Henzi & Ziegel: https://arxiv.org/abs/2109.11761
- Dandapanthula & Ramdas: https://arxiv.org/abs/2501.04130
- Shin, Ramdas & Rinaldo, E-detectors: https://arxiv.org/abs/2203.03532
- Cho et al., fvarseg: https://arxiv.org/abs/2204.02724
- Katsevich & Ramdas: https://arxiv.org/abs/1803.06790
- Zou, Fellouris & Veeravalli: https://www.arxiv.org/abs/1711.02186v1
- Pesaran & Yamagata (J. Financial Econometrics 2024): https://econpapers.repec.org/RePEc:oup:jfinec:v:22:y:2024:i:2:p:407-460.
- Feng et al.: https://arxiv.org/abs/2211.09781
- Correia, Luck & Verner, Failing Banks: https://doi.org/10.1093/qje/qjaf044
- Eisenbach, Lucca & Townsend: https://doi.org/10.1111/jofi.13127
- NY Fed data: https://www.newyorkfed.org/research/banking_research/balance-sheets-income-statements
- FFIEC bulk data: https://cdr.ffiec.gov/public/PWS/DownloadBulkData.aspx
- FDIC failures: https://banks.data.fdic.gov/bankfind-suite/failures
