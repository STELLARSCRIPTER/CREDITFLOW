"""Behavioural reconstruction (ground truth, Layer B only).

For each loan, reconstruct the observed cash-flow path:
  - when it started,
  - when it ended (or was censored),
  - whether it prepaid (slow), prepaid_early (lump-sum at age<3),
    paid to schedule, or defaulted,
  - exposure at default and recoveries (with fixed 6-month lag).

This module uses Layer B (performance) fields ONLY. It never reads
origination features, so it cannot leak into projections.

Assumptions (documented):
  - prepaid_early: Fully Paid with 1 <= months_observed < 3
    (immediate lump-sum payoff; distinct from slow prepayment)
  - prepaid: Fully Paid with 3 <= months_observed < term-1
  - paid_scheduled: Fully Paid with months_observed >= term-1
  - months_observed <= 0: drop entirely (reconstruction failures)
  - recovery_month = default_month + 6  (fixed lag; sensitivity testable)
  - net recovery = recoveries - collection_recovery_fee
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RECOVERY_LAG_MONTHS = 6
MIN_PREPAY_AGE = 3  # months; below this, Fully Paid is "prepaid_early"


def _months_between(start: pd.Series, end: pd.Series) -> pd.Series:
    delta = (end - start)
    return (delta.dt.days / 30.4375).round().astype("Int64")


def reconstruct_actuals(df: pd.DataFrame) -> pd.DataFrame:
    """Input: joined orig+perf frame from apply_eligibility.

    Required columns: id, funded_amnt, term_months, issue_d,
                      loan_status, total_rec_prncp, out_prncp,
                      last_pymnt_d, recoveries, collection_recovery_fee.

    Returns one row per loan with the ground-truth path summary.
    """
    required = [
        "id", "funded_amnt", "term_months", "issue_d",
        "loan_status", "total_rec_prncp", "out_prncp",
        "last_pymnt_d", "recoveries", "collection_recovery_fee",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")

    out = df[required].copy()

    out["start_month"] = out["issue_d"]
    out["observed_end_month"] = out["last_pymnt_d"]
    out["months_observed"] = _months_between(out["start_month"], out["observed_end_month"])

    # Drop reconstruction failures (negative or zero months_observed)
    out = out[out["months_observed"].astype("float64").fillna(-1) > 0].copy()

    status = out["loan_status"].astype(str).str.strip()

    is_fp   = status.eq("Fully Paid")
    is_def  = status.isin(["Charged Off", "Default"])
    is_cens = ~(is_fp | is_def)

    term = out["term_months"].astype("float64")
    mo   = out["months_observed"].astype("float64")

    # Fully Paid splits into three sub-cases
    fp_early    = is_fp & mo.notna() & (mo < MIN_PREPAY_AGE)
    fp_prepaid  = is_fp & mo.notna() & (mo >= MIN_PREPAY_AGE) & (mo < (term - 1))
    fp_scheduled = is_fp & ~fp_early & ~fp_prepaid

    event = pd.Series(index=out.index, dtype="object")
    event[fp_early]     = "prepaid_early"
    event[fp_prepaid]   = "prepaid"
    event[fp_scheduled] = "paid_scheduled"
    event[is_def]       = "default"
    event[is_cens]      = "censored"
    out["terminal_event"] = event

    # Default month
    out["default_month"] = pd.NaT
    out.loc[is_def, "default_month"] = out.loc[is_def, "observed_end_month"]

    # Exposure at default
    ead = out["out_prncp"].astype("float64")
    fallback = (out["funded_amnt"] - out["total_rec_prncp"]).clip(lower=0)
    ead = ead.where(ead.notna() & (ead > 0), fallback)
    out["exposure_at_default"] = np.where(is_def, ead, np.nan)

    # Net recovery
    rec = out["recoveries"].astype("float64").fillna(0.0)
    fee = out["collection_recovery_fee"].astype("float64").fillna(0.0)
    net_rec = (rec - fee).clip(lower=0)
    out["recovery_amount"] = np.where(is_def, net_rec, 0.0)

    # Recovery month
    out["recovery_month"] = pd.NaT
    out.loc[is_def, "recovery_month"] = (
        out.loc[is_def, "default_month"] + pd.offsets.DateOffset(months=RECOVERY_LAG_MONTHS)
    )

    keep = [
        "id", "start_month", "observed_end_month", "months_observed",
        "terminal_event", "default_month", "exposure_at_default",
        "recovery_amount", "recovery_month", "funded_amnt", "term_months",
    ]
    return out[keep].reset_index(drop=True)


def summarise_events(actuals: pd.DataFrame) -> pd.DataFrame:
    """Counts + mean months_observed per terminal event."""
    g = actuals.groupby("terminal_event", dropna=False)
    return pd.DataFrame({
        "count": g.size(),
        "mean_months_observed": g["months_observed"].mean().round(2),
        "defaults": g["default_month"].apply(lambda s: s.notna().sum()),
    }).sort_values("count", ascending=False)