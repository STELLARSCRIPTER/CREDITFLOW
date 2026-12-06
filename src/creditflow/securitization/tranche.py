"""Tranche state — one slice of the securitization capital structure.

Each tranche tracks:
  - initial balance (at issuance)
  - current outstanding balance
  - coupon rate (annual)
  - cumulative interest paid
  - cumulative principal paid
  - cumulative losses absorbed
  - write-down balance (unpaid interest / shortfalls)

Loss allocation: first-loss takes all losses until its balance hits zero,
then next tranche in priority order.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Tranche:
    """Stateful tranche — updated month by month by the waterfall."""
    name: str
    initial_balance: float
    coupon_rate: float          # annual coupon, e.g. 0.05 for 5%

    # Mutable state (initialised to zero)
    balance: float = field(init=False)
    cumulative_interest: float = field(default=0.0, init=False)
    cumulative_principal: float = field(default=0.0, init=False)
    cumulative_loss: float = field(default=0.0, init=False)
    interest_shortfall: float = field(default=0.0, init=False)

    def __post_init__(self):
        self.balance = float(self.initial_balance)

    def monthly_interest_due(self) -> float:
        """Interest accrued this month on outstanding balance."""
        return self.balance * self.coupon_rate / 12.0

    def receive_interest(self, amount_available: float) -> float:
        """Pay interest up to amount_available. Returns amount actually paid."""
        due = self.monthly_interest_due()
        paid = min(due, amount_available)
        self.balance_paid_interest = getattr(self, "balance_paid_interest", 0.0)
        self.cumulative_interest += paid
        # Record any shortfall (paid less than due)
        self.interest_shortfall += (due - paid)
        return paid

    def receive_principal(self, amount_available: float) -> float:
        """Pay principal up to amount_available. Returns amount actually paid."""
        paid = min(self.balance, amount_available)
        self.balance -= paid
        self.cumulative_principal += paid
        return paid

    def absorb_loss(self, loss: float) -> tuple[float, float]:
        """Apply loss to this tranche. Returns (loss_absorbed, loss_passed_to_next).

        This tranche absorbs up to its current balance. Any excess returns as
        `loss_passed_to_next` for the next tranche in priority order.
        """
        absorbed = min(self.balance, loss)
        self.balance -= absorbed
        self.cumulative_loss += absorbed
        remaining = loss - absorbed
        return absorbed, remaining

    def is_outstanding(self) -> bool:
        return self.balance > 1e-6


def build_standard_structure(total_balance: float) -> dict[str, Tranche]:
    """Build the standard 70/20/10 structure with the agreed coupons.

    Returns dict ordered by priority: senior, mezz, equity.
    """
    return {
        "senior": Tranche(
            name="Senior",
            initial_balance=total_balance * 0.70,
            coupon_rate=0.05,
        ),
        "mezz": Tranche(
            name="Mezzanine",
            initial_balance=total_balance * 0.20,
            coupon_rate=0.08,
        ),
        "equity": Tranche(
            name="Equity",
            initial_balance=total_balance * 0.10,
            coupon_rate=0.0,  # residual — no fixed coupon
        ),
    }