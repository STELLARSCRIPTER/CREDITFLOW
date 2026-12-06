import pandas as pd
import pytest

from creditflow.securitization.tranche import Tranche, build_standard_structure
from creditflow.securitization.waterfall import run_waterfall, compute_tranche_summary


def test_tranche_initial_state():
    tr = Tranche(name="Senior", initial_balance=700.0, coupon_rate=0.05)
    assert tr.balance == 700.0
    assert tr.cumulative_interest == 0.0
    assert tr.cumulative_principal == 0.0
    assert tr.cumulative_loss == 0.0
    # Monthly interest due = 700 * 0.05 / 12 = 2.9166...
    assert tr.monthly_interest_due() == pytest.approx(2.91666, rel=1e-4)


def test_loss_allocation_priority():
    """Losses must hit Equity first, then Mezz, then Senior."""
    tr_senior = Tranche("Senior", 700.0, 0.05)
    tr_mezz = Tranche("Mezz", 200.0, 0.08)
    tr_equity = Tranche("Equity", 100.0, 0.0)

    # Apply 150 total loss
    loss = 150.0

    eq_loss, remaining = tr_equity.absorb_loss(loss)
    assert eq_loss == 100.0       # Equity wiped out
    assert remaining == 50.0

    mezz_loss, remaining = tr_mezz.absorb_loss(remaining)
    assert mezz_loss == 50.0      # Mezz absorbs the rest
    assert remaining == 0.0

    # Senior untouched
    assert tr_senior.balance == 700.0


def test_waterfall_basic_monthly_run():
    """One month, one pool row, three tranches."""
    pool = pd.DataFrame([{
        "month": 1,
        "interest_collected": 500.0,
        "principal_collected": 1000.0,
        "recovery_collected": 50.0,
        "default_balance": 0.0,
        "pool_balance": 10000.0,  # for servicing
    }])

    tranches = build_standard_structure(10000.0)  # 7000 / 2000 / 1000
    flows = run_waterfall(pool, tranches, servicing_rate=0.01)

    # Servicing = 10000 * 0.01 / 12 = 8.33
    # Interest available = 500 - 8.33 = 491.67
    # Senior interest due = 7000 * 0.05 / 12 = 29.17
    # Mezz interest due = 2000 * 0.08 / 12 = 13.33
    # Equity gets residual interest = 491.67 - 29.17 - 13.33 = 449.17
    # Principal cash = 1000 + 50 (recovery) = 1050
    # Sequential: Senior first. Senior balance = 7000, so absorbs all 1050.
    # Mezz/Equity get 0 principal.

    df = flows["senior"]
    assert df.loc[0, "senior_interest"] == pytest.approx(29.17, rel=1e-3)
    assert df.loc[0, "mezz_interest"] == pytest.approx(13.33, rel=1e-3)
    assert df.loc[0, "equity_interest"] == pytest.approx(449.17, rel=1e-3)
    assert df.loc[0, "senior_principal"] == pytest.approx(1050.0)


def test_waterfall_loss_allocation_through_engine():
    """Pool default wipes equity then hits mezz."""
    pool = pd.DataFrame([{
        "month": 1,
        "interest_collected": 0.0,
        "principal_collected": 0.0,
        "recovery_collected": 0.0,
        "default_balance": 1500.0,   # 1500 default loss × 90.11% LGD = 1351.65 loss
        "pool_balance": 10000.0,
        "lgd": 0.9011,
    }])

    tranches = build_standard_structure(10000.0)  # Equity=1000, Mezz=2000
    flows = run_waterfall(pool, tranches, servicing_rate=0.01)

    # Equity balance was 1000. Loss = 1351.65.
    # Equity absorbs 1000 → wiped
    # Remaining loss = 351.65 → Mezz absorbs that (from 2000)
    df = flows["equity"]
    assert df.loc[0, "equity_loss"] == pytest.approx(1000.0, rel=1e-3)
    assert df.loc[0, "mezz_loss"] == pytest.approx(351.65, rel=1e-3)
    assert df.loc[0, "senior_loss"] == pytest.approx(0.0)


def test_sequential_pay():
    """Multi-month: Senior is fully paid first, then Mezz."""
    pool = pd.DataFrame([
        {"month": 1, "interest_collected": 0.0, "principal_collected": 5000.0,
         "recovery_collected": 0.0, "default_balance": 0.0, "pool_balance": 10000.0},
        {"month": 2, "interest_collected": 0.0, "principal_collected": 5000.0,
         "recovery_collected": 0.0, "default_balance": 0.0, "pool_balance": 5000.0},
    ])

    tranches = build_standard_structure(10000.0)
    flows = run_waterfall(pool, tranches, servicing_rate=0.0)

    df = flows["senior"]
    # Month 1: 5000 goes entirely to Senior (balance 7000 → 2000)
    # Month 2: 5000 → 2000 to Senior (finishes), 2000 to Mezz (finishes), 1000 to Equity residual
    assert df.loc[0, "senior_principal"] == pytest.approx(5000.0)
    assert df.loc[1, "senior_principal"] == pytest.approx(2000.0)
    assert df.loc[1, "mezz_principal"] == pytest.approx(2000.0)
    assert df.loc[1, "equity_residual"] == pytest.approx(1000.0)


def test_tranche_summary_wal():
    """WAL must be a dollar-weighted average of principal payment months."""
    tranches = build_standard_structure(10000.0)
    # Run a simple 3-month deal where Senior gets 2000/mo → WAL = 2.0
    pool = pd.DataFrame([
        {"month": t, "interest_collected": 0.0, "principal_collected": 2000.0,
         "recovery_collected": 0.0, "default_balance": 0.0, "pool_balance": 10000.0}
        for t in [1, 2, 3]
    ])
    flows = run_waterfall(pool, tranches, servicing_rate=0.0)
    summary = compute_tranche_summary(flows, tranches)

    senior_row = summary[summary["tranche"] == "senior"].iloc[0]
    # Senior gets (2000, 2000, 2000) at months (1, 2, 3)
    # WAL = (2000*1 + 2000*2 + 2000*3) / 6000 = 2.0
    assert senior_row["wal_months"] == pytest.approx(2.0, rel=1e-4)


def test_waterfall_with_zero_principal():
    """All cash flows zero → no division errors, tranches stay intact."""
    pool = pd.DataFrame([{
        "month": 1,
        "interest_collected": 0.0,
        "principal_collected": 0.0,
        "recovery_collected": 0.0,
        "default_balance": 0.0,
        "pool_balance": 10000.0,
    }])
    tranches = build_standard_structure(10000.0)
    flows = run_waterfall(pool, tranches, servicing_rate=0.01)
    summary = compute_tranche_summary(flows, tranches)

    # No losses, no principal → all balances intact
    for name, tr in tranches.items():
        assert tr.balance == tr.initial_balance