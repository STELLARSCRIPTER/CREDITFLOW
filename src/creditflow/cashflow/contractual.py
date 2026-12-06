"""Contractual (scheduled) amortisation engine.

Given origination facts, produce the month-by-month contractual schedule:
  - period (1..n)
  - opening balance
  - interest charged
  - scheduled principal
  - scheduled installment (interest + principal)
  - closing balance

Conventions (locked):
  - monthly rate = annual_apr / 12  (nominal APR, no compounding)
  - installment  = standard annuity formula
  - final period forced to zero the balance (cent-level cleanup)

No behavioural adjustments here. Prepayments/defaults/recoveries live in
behavioral.py and are layered on top.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LoanTerms:
    principal: float
    annual_apr: float      # e.g. 13.99 for 13.99%
    term_months: int


def monthly_rate(annual_apr: float) -> float:
    return annual_apr / 100.0 / 12.0


def scheduled_installment(principal: float, annual_apr: float, term_months: int) -> float:
    """Standard annuity payment. Handles zero-rate loans."""
    r = monthly_rate(annual_apr)
    if term_months <= 0:
        raise ValueError("term_months must be positive")
    if r == 0.0:
        return principal / term_months
    return principal * r / (1.0 - (1.0 + r) ** (-term_months))


def build_schedule(terms: LoanTerms) -> pd.DataFrame:
    """Return the contractual schedule as a DataFrame, one row per month."""
    r = monthly_rate(terms.annual_apr)
    n = int(terms.term_months)
    p = float(terms.principal)
    pmt = scheduled_installment(p, terms.annual_apr, n)

    rows = []
    bal = p
    for period in range(1, n + 1):
        interest = bal * r
        principal = pmt - interest
        # Final-period cleanup: force balance to zero
        if period == n:
            principal = bal
        closing = bal - principal
        if closing < 0 and period == n:
            closing = 0.0
        rows.append(
            dict(
                period=period,
                opening_balance=bal,
                interest=interest,
                principal=principal,
                installment=interest + principal,
                closing_balance=closing,
            )
        )
        bal = closing

    return pd.DataFrame(rows)


# ---------- reconciliation helpers ----------

def reconcile_installment(df_loans: pd.DataFrame) -> pd.Series:
    """Compare modelled installment to LC's reported installment.

    df_loans must contain: funded_amnt, int_rate, term_months, installment.
    Returns the relative error series (modeled - reported) / reported.
    """
    modeled = np.array([
        scheduled_installment(row.funded_amnt, row.int_rate, int(row.term_months))
        for row in df_loans.itertuples()
    ])
    reported = df_loans["installment"].to_numpy()
    return pd.Series((modeled - reported) / reported, index=df_loans.index)


def reconcile_fully_paid_principal(df_loans: pd.DataFrame) -> pd.Series:
    """For fully-paid loans, modelled total principal should equal funded_amnt.
    Also cross-check: funded_amnt should equal total_rec_prncp.
    Returns (funded_amnt - total_rec_prncp) / funded_amnt for Fully Paid loans.
    """
    fp = df_loans[df_loans["loan_status"] == "Fully Paid"].copy()
    return ((fp["funded_amnt"] - fp["total_rec_prncp"]) / fp["funded_amnt"])