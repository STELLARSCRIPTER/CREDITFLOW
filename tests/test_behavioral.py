import numpy as np
import pandas as pd
import pytest

from creditflow.cashflow.behavioral import (
    MIN_PREPAY_AGE,
    RECOVERY_LAG_MONTHS,
    reconstruct_actuals,
    summarise_events,
)


def _mkdf(rows):
    return pd.DataFrame(rows)


def _base_row(**kw):
    d = dict(
        id=1, funded_amnt=10000.0, term_months=36.0,
        issue_d=pd.Timestamp("2015-01-01"),
        loan_status="Fully Paid",
        total_rec_prncp=10000.0, out_prncp=0.0,
        last_pymnt_d=pd.Timestamp("2018-01-01"),
        recoveries=0.0, collection_recovery_fee=0.0,
    )
    d.update(kw)
    return d


def test_prepaid_vs_scheduled():
    df = _mkdf([
        _base_row(id=1, last_pymnt_d=pd.Timestamp("2016-06-01")),   # ~17mo -> prepaid
        _base_row(id=2, last_pymnt_d=pd.Timestamp("2018-01-01")),   # ~36mo -> scheduled
    ])
    out = reconstruct_actuals(df).set_index("id")
    assert out.loc[1, "terminal_event"] == "prepaid"
    assert out.loc[2, "terminal_event"] == "paid_scheduled"


def test_prepaid_early():
    df = _mkdf([
        _base_row(id=3, last_pymnt_d=pd.Timestamp("2015-02-01")),   # ~1mo -> prepaid_early
        _base_row(id=4, last_pymnt_d=pd.Timestamp("2015-03-01")),   # ~2mo -> prepaid_early
        _base_row(id=5, last_pymnt_d=pd.Timestamp("2015-04-01")),   # ~3mo -> prepaid
    ])
    out = reconstruct_actuals(df).set_index("id")
    assert out.loc[3, "terminal_event"] == "prepaid_early"
    assert out.loc[4, "terminal_event"] == "prepaid_early"
    assert out.loc[5, "terminal_event"] == "prepaid"
    assert MIN_PREPAY_AGE == 3


def test_zero_month_dropped():
    df = _mkdf([
        _base_row(id=6, last_pymnt_d=pd.Timestamp("2015-01-01")),   # 0mo -> dropped
    ])
    out = reconstruct_actuals(df)
    assert len(out) == 0


def test_default_event_and_recovery_lag():
    df = _mkdf([
        _base_row(
            id=7, loan_status="Charged Off",
            total_rec_prncp=4000.0, out_prncp=6000.0,
            last_pymnt_d=pd.Timestamp("2016-01-01"),
            recoveries=1500.0, collection_recovery_fee=200.0,
        )
    ])
    out = reconstruct_actuals(df).set_index("id")
    r = out.loc[7]
    assert r["terminal_event"] == "default"
    assert r["exposure_at_default"] == pytest.approx(6000.0)
    assert r["recovery_amount"] == pytest.approx(1300.0)
    assert r["recovery_month"] == pd.Timestamp("2016-07-01")
    assert RECOVERY_LAG_MONTHS == 6


def test_censored():
    df = _mkdf([_base_row(id=8, loan_status="Current", last_pymnt_d=pd.Timestamp("2017-01-01"))])
    out = reconstruct_actuals(df).set_index("id")
    assert out.loc[8, "terminal_event"] == "censored"
    assert pd.isna(out.loc[8, "default_month"])


def test_exposure_fallback():
    df = _mkdf([
        _base_row(
            id=9, loan_status="Charged Off",
            total_rec_prncp=3000.0, out_prncp=0.0,
            last_pymnt_d=pd.Timestamp("2016-01-01"),
        )
    ])
    out = reconstruct_actuals(df).set_index("id")
    assert out.loc[9, "exposure_at_default"] == pytest.approx(7000.0)


def test_summary_includes_new_event():
    df = _mkdf([
        _base_row(id=1, last_pymnt_d=pd.Timestamp("2016-06-01")),
        _base_row(id=2, last_pymnt_d=pd.Timestamp("2018-01-01")),
        _base_row(id=3, last_pymnt_d=pd.Timestamp("2015-02-01")),   # prepaid_early
        _base_row(id=4, loan_status="Charged Off",
                  total_rec_prncp=4000.0, out_prncp=6000.0,
                  last_pymnt_d=pd.Timestamp("2016-01-01")),
        _base_row(id=5, loan_status="Current", last_pymnt_d=pd.Timestamp("2017-01-01")),
    ])
    s = summarise_events(reconstruct_actuals(df))
    assert set(s.index) >= {"prepaid", "prepaid_early", "paid_scheduled", "default", "censored"}