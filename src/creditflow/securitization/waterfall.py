"""Monthly waterfall engine.

Given a pool's monthly cash flows (interest, scheduled principal, prepayments,
recoveries, defaults) and a capital structure (senior/mezz/equity tranches),
distribute cash and losses according to standard ABS priority of payments.

Distribution order (per month):
  1. Deduct servicing fee from total collections
  2. Pay Senior interest (unpaid amounts accrue as shortfall)
  3. Pay Mezz interest (unpaid amounts accrue as shortfall)
  4. Apply credit losses (equity -> mezz -> senior)
  5. Pay Senior principal (sequential pay)
  6. Pay Mezz principal
  7. Residual (if any) to Equity

Assumptions (documented):
  - Sequential pay (senior amortises fully before mezz begins principal)
  - Losses allocated bottom-up (equity first)
  - Interest shortfalls tracked but not paid later (simplification)
  - Equity coupon = 0, gets only residual
"""
from __future__ import annotations

import pandas as pd
from .tranche import Tranche


def run_waterfall(
    pool_cashflows: pd.DataFrame,
    tranches: dict[str, Tranche],
    servicing_rate: float = 0.01,
) -> dict[str, pd.DataFrame]:
    """Run the waterfall month by month.

    pool_cashflows must have columns:
      month (int, 1..N),
      interest_collected, principal_collected, recovery_collected,
      default_balance   (outstanding principal that defaulted this month)

    Returns: dict of {tranche_name: monthly_flows_dataframe}
    """
    required = {"month", "interest_collected", "principal_collected",
                "recovery_collected", "default_balance"}
    missing = required - set(pool_cashflows.columns)
    if missing:
        raise KeyError(f"pool_cashflows missing: {sorted(missing)}")

    # Extract tranches in priority order
    senior = tranches["senior"]
    mezz = tranches["mezz"]
    equity = tranches["equity"]

    records = []
    for _, row in pool_cashflows.sort_values("month").iterrows():
        # --- 1. Pool collections & servicing ---
        total_interest = float(row["interest_collected"])
        total_principal = float(row["principal_collected"])
        total_recovery = float(row["recovery_collected"])
        pool_outstanding = float(row.get("pool_balance", 0.0))  # optional

        # Servicing fee = servicing_rate * outstanding pool balance / 12
        servicing_fee = pool_outstanding * servicing_rate / 12.0

        # Available cash for tranches
        interest_cash = max(0.0, total_interest - servicing_fee)
        principal_cash = total_principal + total_recovery

        # --- 2 & 3. Interest distributions ---
        senior_interest = senior.receive_interest(interest_cash)
        interest_cash -= senior_interest

        mezz_interest = mezz.receive_interest(interest_cash)
        interest_cash -= mezz_interest

        # Equity receives any residual interest
        equity_interest = interest_cash
        equity.cumulative_interest += equity_interest

        # --- 4. Apply credit losses bottom-up ---
        loss_total = float(row["default_balance"]) * _current_lgd(row)
        loss_remaining = loss_total

        equity_loss, loss_remaining = equity.absorb_loss(loss_remaining)
        mezz_loss, loss_remaining = mezz.absorb_loss(loss_remaining)
        senior_loss, loss_remaining = senior.absorb_loss(loss_remaining)

        # --- 5 & 6. Sequential principal ---
        senior_principal = senior.receive_principal(principal_cash)
        principal_cash -= senior_principal

        mezz_principal = mezz.receive_principal(principal_cash)
        principal_cash -= mezz_principal

        # --- 7. Residual to equity ---
        equity_residual = principal_cash
        equity.receive_principal(equity_residual)

        records.append({
            "month": int(row["month"]),
            "total_interest": total_interest,
            "total_principal": total_principal,
            "total_recovery": total_recovery,
            "loss_total": loss_total,
            "servicing_fee": servicing_fee,
            "senior_interest": senior_interest,
            "mezz_interest": mezz_interest,
            "equity_interest": equity_interest,
            "senior_principal": senior_principal,
            "mezz_principal": mezz_principal,
            "equity_residual": equity_residual,
            "equity_loss": equity_loss,
            "mezz_loss": mezz_loss,
            "senior_loss": senior_loss,
            "senior_balance": senior.balance,
            "mezz_balance": mezz.balance,
            "equity_balance": equity.balance,
            "senior_shortfall": senior.interest_shortfall,
            "mezz_shortfall": mezz.interest_shortfall,
        })

    flow_df = pd.DataFrame(records)
    return {name: flow_df for name in tranches.keys()}


def _current_lgd(row) -> float:
    """Placeholder: assume 90.11% LGD unless the pool row provides one."""
    return float(row.get("lgd", 0.9011))


def compute_tranche_summary(flows: dict[str, pd.DataFrame],
                              tranches: dict[str, Tranche]) -> pd.DataFrame:
    """End-of-deal summary per tranche: WAL, IRR-equivalent, losses, etc."""
    rows = []
    for name, tr in tranches.items():
        df = flows[name]
        total_interest = df[f"{name}_interest"].sum() if f"{name}_interest" in df else 0.0
        total_principal = df[f"{name}_principal"].sum() if f"{name}_principal" in df else 0.0
        total_loss = df[f"{name}_loss"].sum() if f"{name}_loss" in df else 0.0

        # WAL = weighted-average life = sum(t * principal_t) / total_principal
        if total_principal > 0:
            wal = (df["month"] * df[f"{name}_principal"]).sum() / total_principal
        else:
            wal = 0.0

        rows.append({
            "tranche": name,
            "initial_balance": tr.initial_balance,
            "final_balance": tr.balance,
            "total_interest": total_interest,
            "total_principal": total_principal,
            "total_loss": total_loss,
            "loss_pct": total_loss / tr.initial_balance if tr.initial_balance else 0.0,
            "wal_months": wal,
        })
    return pd.DataFrame(rows)