"""Public-data extract + pseudo-real-time baseline for the peer-group calibration monitor.

STATUS: written and syntax-checked, NOT RUN.  This session's network proxy refuses api.fdic.gov,
banks.data.fdic.gov, cdr.ffiec.gov and www.newyorkfed.org.  Run it on a machine with ordinary internet.
Every field name below must be checked against the source's own definitions on the first run; the script
stops with a clear message if a requested field is absent.

Route A (default, fully scripted): FDIC BankFind Suite API (https://api.fdic.gov/banks/)
    /financials   quarterly Call Report aggregates per institution (key CERT, REPDTE), 1984Q1 onward
    /institutions identifiers (CERT, FED_RSSD), specialization group, charter class, active flag
    /history      structure events (mergers, charter changes), to flag bank-quarters with acquisitions
    /failures     failures and assistance transactions (CERT, FAILDATE), the consequence outcome
Route B (manual download, cross-check of the YTD conversion): FFIEC CDR bulk "Call Reports -- Single Period"
    tab-delimited schedule files keyed by IDRSSD; Schedule RI-B Part I: RIAD4635 charge-offs, RIAD4605 recoveries
    (both year-to-date); loans RCON2122 / RCFD2122.
Route C (long history, 1959-): New York Fed historical Call Report files (Stata, keyed by id_rssd and date),
    the source used by Correia, Luck and Verner (Failing Banks).  Same YTD logic for income items.

Outcome: quarterly net charge-off rate (annualized, % of average loans)
    NCO_ytd(q) = charge-offs_ytd - recoveries_ytd
    NCO_qtr(q) = NCO_ytd(q)                      if q is a first calendar quarter
               = NCO_ytd(q) - NCO_ytd(q-1)       otherwise (same bank, consecutive quarters)
    rate(q)    = 400 * NCO_qtr(q) / mean(loans(q), loans(q-1))
Usage:
    python3 bank_extract.py fetch   --start 2001 --end 2024 --out data/
    python3 bank_extract.py build   --data data/ --out panel.parquet
    python3 bank_extract.py check   --data data/ [--ffiec-dir cdr_bulk/]    # coverage/missingness/YTD audit
    python3 bank_extract.py baseline --panel panel.parquet --out errors.parquet --window 20
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://api.fdic.gov/banks"
FIN_FIELDS = [            # FDIC financials variable names: verify against the API definitions on first run
    "CERT", "REPDTE", "ASSET", "LNLSGR", "LNLSNET", "DRLNLS", "CRLNLS", "NTLNLS",
    "ELNATR", "LNATRES", "NCLNLS", "P3ASSET", "P9ASSET", "NAASSET", "EQ", "NETINC",
]
INST_FIELDS = ["CERT", "FED_RSSD", "NAME", "STALP", "SPECGRP", "BKCLASS", "ACTIVE", "ESTYMD", "ENDEFYMD"]
FAIL_FIELDS = ["CERT", "NAME", "FAILDATE", "SAVR", "RESTYPE", "QBFASSET", "COST"]


def get(endpoint, params, retries=4):
    import requests
    for k in range(retries):
        r = requests.get(f"{API}/{endpoint}", params=params, timeout=120)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 ** k)
    raise RuntimeError(f"{endpoint}: HTTP {r.status_code} {r.text[:300]}")


def paged(endpoint, fields, filters=None, sort_by=None, limit=10000):
    out, offset = [], 0
    while True:
        p = dict(fields=",".join(fields), limit=limit, offset=offset, format="json")
        if filters: p["filters"] = filters
        if sort_by: p["sort_by"] = sort_by
        js = get(endpoint, p)
        rows = [d["data"] for d in js.get("data", [])]
        out += rows
        total = js.get("meta", {}).get("total", len(out))
        offset += limit
        if offset >= total or not rows:
            break
    df = pd.DataFrame(out)
    missing = [f for f in fields if f not in df.columns]
    if missing:
        sys.exit(f"{endpoint}: fields not returned {missing}; check the API definitions and edit the field lists.")
    return df


def fetch(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for y in range(args.start, args.end + 1):
        f = out / f"financials_{y}.parquet"
        if f.exists(): continue
        df = paged("financials", FIN_FIELDS, filters=f"REPDTE:[{y}0101 TO {y}1231]", sort_by="CERT")
        df.to_parquet(f); print(y, len(df), "bank-quarters")
    paged("institutions", INST_FIELDS).to_parquet(out / "institutions.parquet")
    paged("failures", FAIL_FIELDS).to_parquet(out / "failures.parquet")
    # structure changes (mergers etc.); the change-code list should be checked against the API definitions
    paged("history", ["CERT", "CHANGECODE", "EFFDATE", "ACQ_CERT", "OUT_CERT", "SUR_CERT"]).to_parquet(out / "history.parquet")
    json.dump(dict(retrieved=time.strftime("%Y-%m-%d"), source=API, fields=FIN_FIELDS), open(out / "manifest.json", "w"))


def ytd_to_quarter(df, col):
    """Quarterly flow from a year-to-date item; nan when the previous quarter of the same year is missing."""
    df = df.sort_values(["CERT", "date"])
    prev = df.groupby("CERT")[col].shift(1)
    prev_date = df.groupby("CERT")["date"].shift(1)
    consecutive = (df["date"] - pd.offsets.QuarterEnd(1)).eq(prev_date)
    q1 = df["date"].dt.quarter.eq(1)
    return np.where(q1, df[col], np.where(consecutive, df[col] - prev, np.nan))


def build(args):
    d = Path(args.data)
    fin = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("financials_*.parquet"))])
    fin["date"] = pd.to_datetime(fin["REPDTE"].astype(str), format="%Y%m%d")
    for c in FIN_FIELDS[2:]:
        fin[c] = pd.to_numeric(fin[c], errors="coerce")
    fin = fin.sort_values(["CERT", "date"]).reset_index(drop=True)
    fin["nco_ytd"] = fin["DRLNLS"] - fin["CRLNLS"]
    fin["nco_q"] = ytd_to_quarter(fin, "nco_ytd")
    fin["prov_q"] = ytd_to_quarter(fin, "ELNATR")
    avg_loans = (fin["LNLSGR"] + fin.groupby("CERT")["LNLSGR"].shift(1)) / 2
    fin["nco_rate"] = 400 * fin["nco_q"] / avg_loans
    fin["npl"] = 100 * fin["NCLNLS"] / fin["LNLSGR"]
    fin["alll"] = 100 * fin["LNATRES"] / fin["LNLSGR"]
    fin["dloans"] = np.log(fin["LNLSGR"]).groupby(fin["CERT"]).diff()
    # merger flag: the bank absorbed another institution during the quarter (outcome and growth not comparable)
    hist = pd.read_parquet(d / "history.parquet")
    hist["date"] = pd.to_datetime(hist["EFFDATE"].astype(str).str[:10], errors="coerce") + pd.offsets.QuarterEnd(0)
    acq = hist.dropna(subset=["SUR_CERT"]).assign(CERT=lambda x: pd.to_numeric(x["SUR_CERT"], errors="coerce"))
    acq = acq[["CERT", "date"]].drop_duplicates().assign(merger_q=1)
    fin["CERT"] = pd.to_numeric(fin["CERT"])
    fin = fin.merge(acq, on=["CERT", "date"], how="left").fillna({"merger_q": 0})
    inst = pd.read_parquet(d / "institutions.parquet"); inst["CERT"] = pd.to_numeric(inst["CERT"])
    fin = fin.merge(inst[["CERT", "FED_RSSD", "SPECGRP", "STALP", "BKCLASS"]], on="CERT", how="left")
    # sample rules: positive loans >= $25m, drop merger quarters, winsorize the rate at [-1, 25] percent (flagged)
    fin["keep"] = (fin["LNLSGR"] >= 25_000) & fin["merger_q"].eq(0) & fin["nco_rate"].notna()
    fin["nco_rate_w"] = fin["nco_rate"].clip(-1, 25)
    fin.to_parquet(args.out)
    print(f"panel: {fin.CERT.nunique()} banks, {fin.date.nunique()} quarters, {int(fin.keep.sum())} usable bank-quarters")


def check(args):
    """The audit the brief asks for, printed as a table: coverage, identifiers, missingness, YTD checks."""
    d = Path(args.data)
    p = pd.read_parquet(args.panel) if getattr(args, "panel", None) else None
    fin = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("financials_*.parquet"))])
    fin["date"] = pd.to_datetime(fin["REPDTE"].astype(str), format="%Y%m%d")
    print("quarters:", fin.date.min().date(), "to", fin.date.max().date(), "| banks per quarter (min/median/max):",
          fin.groupby("date").CERT.nunique().agg(["min", "median", "max"]).tolist())
    print("missing share by field:\n", fin[FIN_FIELDS].isna().mean().round(4).to_string())
    for c in ["DRLNLS", "CRLNLS", "ELNATR"]:
        fin[c] = pd.to_numeric(fin[c], errors="coerce")
    fin = fin.sort_values(["CERT", "date"])
    fin["dr_q"] = ytd_to_quarter(fin, "DRLNLS")
    print("YTD audit: share of negative quarterly gross charge-offs (should be ~0; non-zero flags amendments, "
          "fiscal-year or merger restatements):", float((fin.dr_q < 0).mean()))
    gaps = fin.groupby("CERT").date.diff().dt.days.gt(95).mean()
    print("share of bank-quarters following a reporting gap:", float(gaps))
    if args.ffiec_dir:   # cross-check against FFIEC bulk RI-B (RIAD4635/RIAD4605) for the quarters provided
        for f in sorted(Path(args.ffiec_dir).glob("*Schedule RIB*.txt")):
            s = pd.read_csv(f, sep="\t", skiprows=[1], low_memory=False)
            s = s[["IDRSSD", "RIAD4635", "RIAD4605"]].apply(pd.to_numeric, errors="coerce")
            print(f.name, "rows", len(s), "| nco_ytd (thousands) median", float((s.RIAD4635 - s.RIAD4605).median()))
        print("Join on FED_RSSD = IDRSSD and compare with DRLNLS-CRLNLS for the same REPDTE.")


def baseline(args):
    """Pseudo-real-time forecaster: for each quarter t, fit pooled OLS with bank fixed effects on quarters
    [t-W, t-1] (only data reported by then; Call Reports are due ~30 days after quarter end, so the forecast for
    quarter t made after the t-1 filing deadline uses data through t-1) and predict nco_rate(t) from t-1 values."""
    p = pd.read_parquet(args.panel)
    p = p[p.keep].sort_values(["CERT", "date"]).copy()
    feats = ["nco_rate_w", "npl", "alll", "dloans"]
    for f in feats:
        p[f + "_l1"] = p.groupby("CERT")[f].shift(1)
    lagged = [f + "_l1" for f in feats]
    p = p.dropna(subset=lagged + ["nco_rate_w"])
    quarters = np.sort(p.date.unique())
    out = []
    for j in range(args.window, len(quarters)):
        tr = p[p.date.isin(quarters[j - args.window:j])]
        te = p[p.date.eq(quarters[j])]
        Xtr = tr[lagged].to_numpy(); ytr = tr["nco_rate_w"].to_numpy()
        gm = tr.groupby("CERT")
        Xd = Xtr - gm[lagged].transform("mean").to_numpy(); yd = ytr - gm["nco_rate_w"].transform("mean").to_numpy()
        b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
        fe = (tr.groupby("CERT")["nco_rate_w"].mean() - tr.groupby("CERT")[lagged].mean() @ b)
        pooled = float(ytr.mean() - Xtr.mean(0) @ b)
        a = te["CERT"].map(fe).fillna(pooled).to_numpy()   # entrants: pooled intercept
        m = a + te[lagged].to_numpy() @ b
        out.append(te[["CERT", "FED_RSSD", "date", "SPECGRP", "STALP", "nco_rate_w"]].assign(forecast=m))
    e = pd.concat(out)
    e["error"] = e["nco_rate_w"] - e["forecast"]
    e.to_parquet(args.out)
    print("errors:", len(e), "bank-quarters;", e.date.nunique(), "forecast quarters; mean error by year:")
    print(e.groupby(e.date.dt.year).error.mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch"); a.add_argument("--start", type=int, default=2001); a.add_argument("--end", type=int, default=2024); a.add_argument("--out", default="data")
    a = sub.add_parser("build"); a.add_argument("--data", default="data"); a.add_argument("--out", default="panel.parquet")
    a = sub.add_parser("check"); a.add_argument("--data", default="data"); a.add_argument("--ffiec-dir", default=None); a.add_argument("--panel", default=None)
    a = sub.add_parser("baseline"); a.add_argument("--panel", default="panel.parquet"); a.add_argument("--out", default="errors.parquet"); a.add_argument("--window", type=int, default=20)
    args = ap.parse_args()
    dict(fetch=fetch, build=build, check=check, baseline=baseline)[args.cmd](args)
