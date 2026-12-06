import math
import pandas as pd
import pytest

from creditflow.cashflow.contractual import (
    LoanTerms,
    build_schedule,
    scheduled_installment,
    monthly_rate,
)


def test_zero_rate():
    assert scheduled_installment(1200.0, 0.0, 12) == pytest.approx(100.0)


def test_installment_formula_known_value():
    # 10000 @ 12% APR, 24 months -> ~470.73 (annuity formula)
    pmt = scheduled_installment(10000.0, 12.0, 24)
    assert pmt == pytest.approx(470.7347, rel=1e-4)


def test_schedule_zeros_out():
    terms = LoanTerms(principal=10000.0, annual_apr=13.99, term_months=36)
    sched = build_schedule(terms)
    assert len(sched) == 36
    # total principal == principal
    assert sched["principal"].sum() == pytest.approx(10000.0, abs=1e-6)
    # closing balance zero
    assert sched["closing_balance"].iloc[-1] == pytest.approx(0.0, abs=1e-6)
    # opening of period 1 == principal
    assert sched["opening_balance"].iloc[0] == pytest.approx(10000.0)


def test_schedule_consistency():
    terms = LoanTerms(principal=15000.0, annual_apr=8.5, term_months=60)
    sched = build_schedule(terms)
    # opening_t == closing_{t-1}
    for t in range(1, len(sched)):
        assert sched["opening_balance"].iloc[t] == pytest.approx(
            sched["closing_balance"].iloc[t-1], abs=1e-9
        )
    # installment = interest + principal every row
    diff = (sched["interest"] + sched["principal"] - sched["installment"]).abs().max()
    assert diff < 1e-9