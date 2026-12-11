# Research notes

Two research assessments, each with notes, code, simulation outputs and a self-contained HTML report.

| Folder | Question | Decision |
|---|---|---|
| [`bank-risk-monitoring/`](bank-risk-monitoring/NOTES.md) | When has an adaptive bank early-warning model begun to persistently underestimate losses for a peer group, early enough for supervisory review? | Narrow: certify relative peer-group bias; the core theory is a harm–information limit for detection before the model self-corrects. Real-data extract still to do. |
| [`changepoint-uq/`](changepoint-uq/NOTES.md) | Uncertainty quantification for the number of diversification breakdowns | Narrow: replace the jump count with an excursion count; drop the quantum component. |

All numbers are from simulations. No real bank or market data is included.

Requirements: Python 3 with NumPy, SciPy and pandas (plus pyarrow and requests for `bank_extract.py`). R is needed only for `changepoint-uq/code/repro.R`.
