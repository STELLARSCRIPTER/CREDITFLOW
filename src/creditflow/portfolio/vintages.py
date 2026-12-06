"""Vintage construction and analysis.

A vintage = the cohort of loans originated in a given calendar quarter
(e.g. 2015Q1). Standard in consumer credit because origination conditions
cluster by quarter; used for diagnostics, stability analysis, and as a
first-class dimension of the ABS pool and the vintage backtest.

Reads: actuals.parquet (produced by behavioral.reconstruct_actuals)
Produces: per-loan vintage tag + per-vintage summary + cumulative default curves.
"""
from __future__ import annotations

import pandas as pd


def assign_vintage(actuals: pd.DataFrame) -> pd.DataFrame:
    """Add `vintage` column like '2015Q1'. Uses start_month (origination)."""
    out = actuals.copy()
    sm = pd.to_datetime(out["start_month"], errors="coerce")
    q = sm.dt.quarter.fillna(0).astype(int)
    y = sm.dt.year
    out["vintage"] = y.astype("Int64").astype(str) + "Q" + q.astype(str)
    out.loc[sm.isna(), "vintage"] = pd.NA
    return out


def vintage_event_summary(act: pd.DataFrame) -> pd.DataFrame:
    """Rows: vintage; Columns: counts/shares per terminal event."""
    df = act.dropna(subset=["vintage"])
    g = df.groupby(["vintage", "terminal_event"]).size().unstack(fill_value=0)
    total = g.sum(axis=1)
    out = g.copy()
    out["total"] = total
    out["default_share"] = (out.get("default", 0) / total).round(4)
    out["prepaid_share"] = (out.get("prepaid", 0) / total).round(4)
    return out.sort_index()


def cumulative_default_curve(act: pd.DataFrame, horizons: list[int] | None = None) -> pd.DataFrame:
    """For each vintage, cumulative % of loans in that vintage that had defaulted
    by month h after origination. Denominator = all loans in the vintage."""
    if horizons is None:
        horizons = [6, 12, 18, 24, 36, 48, 60]

    df = act.dropna(subset=["vintage"]).copy()
    df["default_month_offset"] = (
        (pd.to_datetime(df["default_month"]) - pd.to_datetime(df["start_month"]))
        .dt.days / 30.4375
    )
    denom = df.groupby("vintage").size()

    rows = []
    for h in horizons:
        cum_defaults = (
            df[df["terminal_event"] == "default"]
            .groupby("vintage")
            .apply(lambda x: (x["default_month_offset"] <= h).sum(), include_groups=False)
        )
        share = (cum_defaults.reindex(denom.index).fillna(0) / denom).round(4)
        share.name = f"m{h}"
        rows.append(share)

    out = pd.concat(rows, axis=1)
    out.index.name = "vintage"
    return out