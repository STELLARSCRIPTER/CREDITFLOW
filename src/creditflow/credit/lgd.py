"""Loss Given Default (LGD) modelling.

Uses the reconstructed actuals (Layer B): for each defaulted loan,
compute LGD = (EAD - Recovery) / EAD, then aggregate by grade/vintage.

Outputs an LGD surface consumed by the waterfall in Step 7.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_loan_lgd(actuals: pd.DataFrame) -> pd.DataFrame:
    """Per-loan LGD for defaulted loans.

    Returns a frame with id, vintage, grade, term_months, EAD, recovery, LGD.
    """
    df = actuals.copy()
    defaults = df[df["terminal_event"] == "default"].copy()

    # Only loans with valid EAD > 0 are meaningful
    defaults = defaults[defaults["exposure_at_default"].fillna(0) > 0].copy()

    defaults["recovery_amount"] = defaults["recovery_amount"].fillna(0.0)
    # Cap recovery at EAD (data sometimes has anomalies)
    defaults["recovery_amount"] = np.minimum(
        defaults["recovery_amount"], defaults["exposure_at_default"]
    )

    defaults["lgd"] = 1.0 - (defaults["recovery_amount"] / defaults["exposure_at_default"])
    # Clamp to [0, 1] to kill any float artifacts
    defaults["lgd"] = defaults["lgd"].clip(lower=0.0, upper=1.0)

    keep = ["id", "vintage", "grade", "term_months",
            "exposure_at_default", "recovery_amount", "lgd"]
    return defaults[keep].reset_index(drop=True)


def aggregate_lgd(loan_lgd: pd.DataFrame,
                  group_cols: list[str] | None = None) -> pd.DataFrame:
    """Aggregate LGD by group (default: grade × vintage × term)."""
    if group_cols is None:
        group_cols = ["grade", "vintage", "term_months"]

    g = loan_lgd.groupby(group_cols, observed=True)
    out = pd.DataFrame({
        "n_defaults":   g.size(),
        "lgd_mean":     g["lgd"].mean(),
        "lgd_median":   g["lgd"].median(),
        "ead_total":    g["exposure_at_default"].sum(),
        "recovery_total": g["recovery_amount"].sum(),
    }).reset_index()

    # Pooled LGD (weighted by EAD) — what the waterfall actually uses
    out["lgd_weighted"] = 1.0 - (out["recovery_total"] / out["ead_total"])
    out["lgd_weighted"] = out["lgd_weighted"].clip(0.0, 1.0)

    # For tiny sample cells, fall back to pooled median — caller decides
    out = out.sort_values(group_cols).reset_index(drop=True)
    return out


def summary_by_grade(loan_lgd: pd.DataFrame) -> pd.DataFrame:
    """Grade-level LGD summary — the headline numbers."""
    g = loan_lgd.groupby("grade", observed=True)
    out = pd.DataFrame({
        "n_defaults":     g.size(),
        "lgd_mean":       g["lgd"].mean().round(4),
        "lgd_median":     g["lgd"].median().round(4),
        "ead_total":      g["exposure_at_default"].sum().round(0),
        "recovery_total": g["recovery_amount"].sum().round(0),
    })
    out["lgd_weighted"] = (1.0 - (out["recovery_total"] / out["ead_total"])).round(4)
    return out.reset_index()


def summary_by_vintage(loan_lgd: pd.DataFrame) -> pd.DataFrame:
    """Vintage-level LGD — reveals crisis-era recovery differences."""
    g = loan_lgd.groupby("vintage", observed=True)
    out = pd.DataFrame({
        "n_defaults":     g.size(),
        "lgd_weighted":   (1.0 - g["recovery_amount"].sum() / g["exposure_at_default"].sum()).round(4),
    })
    return out.reset_index()