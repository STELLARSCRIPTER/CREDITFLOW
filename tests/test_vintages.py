import pandas as pd
import pytest

from creditflow.portfolio.vintages import (
    assign_vintage,
    vintage_event_summary,
    cumulative_default_curve,
)


def _mk_actuals(rows):
    return pd.DataFrame(rows)


def _row(id, start, event, default_month=None):
    return dict(
        id=id,
        start_month=pd.Timestamp(start),
        observed_end_month=pd.Timestamp(start),
        months_observed=12,
        terminal_event=event,
        default_month=pd.Timestamp(default_month) if default_month else pd.NaT,
        exposure_at_default=None,
        recovery_amount=0.0,
        recovery_month=pd.NaT,
        funded_amnt=10000.0,
        term_months=36.0,
    )


def test_assign_vintage_basic():
    df = _mk_actuals([
        _row(1, "2015-01-01", "default", "2016-01-01"),
        _row(2, "2015-05-01", "prepaid"),
        _row(3, "2016-10-01", "paid_scheduled"),
    ])
    out = assign_vintage(df)
    assert out.loc[0, "vintage"] == "2015Q1"
    assert out.loc[1, "vintage"] == "2015Q2"
    assert out.loc[2, "vintage"] == "2016Q4"


def test_event_summary_shares():
    df = _mk_actuals([
        _row(1, "2015-01-01", "default", "2016-01-01"),
        _row(2, "2015-02-01", "prepaid"),
        _row(3, "2015-03-01", "paid_scheduled"),
        _row(4, "2015-04-01", "default", "2016-06-01"),
    ])
    out = assign_vintage(df)
    s = vintage_event_summary(out)
    assert s.loc["2015Q1", "total"] == 3
    assert s.loc["2015Q1", "default"] == 1
    assert s.loc["2015Q1", "default_share"] == pytest.approx(1/3, abs=1e-4)


def test_cumulative_default_curve():
    # 4 loans in 2015Q1: 1 defaults at month 6, 1 at month 12, 2 survive
    df = _mk_actuals([
        _row(1, "2015-01-01", "default", "2015-07-01"),   # ~6mo
        _row(2, "2015-01-01", "default", "2016-01-01"),   # ~12mo
        _row(3, "2015-01-01", "prepaid"),
        _row(4, "2015-01-01", "paid_scheduled"),
    ])
    out = assign_vintage(df)
    curve = cumulative_default_curve(out, horizons=[6, 12])
    # By month 6: 1/4 = 25% had defaulted
    # By month 12: 2/4 = 50%
    assert curve.loc["2015Q1", "m6"] == pytest.approx(0.25, abs=0.01)
    assert curve.loc["2015Q1", "m12"] == pytest.approx(0.50, abs=0.01)