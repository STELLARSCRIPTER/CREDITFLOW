import numpy as np
import pandas as pd
import pytest

from creditflow.credit.lgd import (
    compute_loan_lgd,
    aggregate_lgd,
    summary_by_grade,
    summary_by_vintage,
)


def _act_row(id, event, ead=10000.0, rec=2000.0, grade="C", vintage="2015Q1", term=36):
    return dict(
        id=id, terminal_event=event, vintage=vintage, grade=grade,
        term_months=term, exposure_at_default=ead, recovery_amount=rec,
    )


def test_only_defaults_included():
    df = pd.DataFrame([
        _act_row(1, "default", ead=10000, rec=2000),
        _act_row(2, "prepaid"),
        _act_row(3, "paid_scheduled"),
        _act_row(4, "censored"),
    ])
    out = compute_loan_lgd(df)
    assert len(out) == 1
    assert out.loc[0, "id"] == 1


def test_lgd_calculation():
    df = pd.DataFrame([_act_row(1, "default", ead=10000, rec=2000)])
    out = compute_loan_lgd(df)
    # LGD = (10000-2000)/10000 = 0.80
    assert out.loc[0, "lgd"] == pytest.approx(0.80)


def test_zero_recovery_gives_full_lgd():
    df = pd.DataFrame([_act_row(1, "default", ead=10000, rec=0)])
    out = compute_loan_lgd(df)
    assert out.loc[0, "lgd"] == pytest.approx(1.0)


def test_recovery_capped_at_ead():
    df = pd.DataFrame([_act_row(1, "default", ead=10000, rec=15000)])  # over-recovery anomaly
    out = compute_loan_lgd(df)
    assert out.loc[0, "lgd"] == pytest.approx(0.0)  # not negative


def test_zero_ead_excluded():
    df = pd.DataFrame([_act_row(1, "default", ead=0.0, rec=0)])
    out = compute_loan_lgd(df)
    assert len(out) == 0


def test_aggregate_weighted_lgd():
    df = pd.DataFrame([
        _act_row(1, "default", ead=10000, rec=2000, grade="A"),
        _act_row(2, "default", ead=10000, rec=8000, grade="A"),
    ])
    loan_lgd = compute_loan_lgd(df)
    agg = aggregate_lgd(loan_lgd, group_cols=["grade"])
    # Weighted: (10000+10000 - 2000-8000) / (10000+10000) = 0.5
    assert agg.loc[0, "lgd_weighted"] == pytest.approx(0.5)


def test_summary_shapes():
    df = pd.DataFrame([
        _act_row(1, "default", ead=10000, rec=2000, grade="A"),
        _act_row(2, "default", ead=10000, rec=8000, grade="A"),
        _act_row(3, "default", ead=10000, rec=1000, grade="C"),
    ])
    loan_lgd = compute_loan_lgd(df)
    g = summary_by_grade(loan_lgd)
    assert set(g["grade"]) == {"A", "C"}
    assert "lgd_weighted" in g.columns
    v = summary_by_vintage(loan_lgd)
    assert len(v) == 1  # only 2015Q1