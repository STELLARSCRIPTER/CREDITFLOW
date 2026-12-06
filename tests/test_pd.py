import numpy as np
import pandas as pd
import pytest

from creditflow.credit.pd import (
    AGE_BIN_LABELS,
    age_to_bin,
    attach_features,
    build_panel,
    panel_summary,
)


def _loan(id, start, term, months_obs, event, default_month=None, **feat):
    base = dict(
        id=id,
        start_month=pd.Timestamp(start),
        term_months=term,
        months_observed=months_obs,
        terminal_event=event,
        default_month=pd.Timestamp(default_month) if default_month else pd.NaT,
        grade="B",
        int_rate=12.0,
        dti=20.0,
        fico_range_low=700.0,
        annual_inc=60000.0,
        revol_util=30.0,
        home_ownership="RENT",
        purpose="debt_consolidation",
    )
    base.update(feat)
    return base


def test_age_to_bin_boundaries():
    ages = pd.Series([1, 2, 3, 4, 6, 7, 9, 10, 12, 13, 18, 19, 24, 25,
                      30, 31, 36, 37, 42, 43, 48, 49, 54, 55, 60, 61])
    b = age_to_bin(ages)
    assert b.iloc[0]  == "1"
    assert b.iloc[3]  == "4-6"
    assert b.iloc[25] is pd.NA
    assert len(AGE_BIN_LABELS) == 14


def test_panel_default():
    df = pd.DataFrame([_loan(1, "2015-01-01", 36, 10, "default", "2015-09-01")])
    p = build_panel(df)
    assert len(p) == 8
    assert (p.loc[p["t"] == 8, "event"] == 1).all()


def test_panel_prepaid():
    df = pd.DataFrame([_loan(2, "2015-01-01", 36, 14, "prepaid")])
    p = build_panel(df)
    assert len(p) == 14
    assert (p.loc[p["t"] == 14, "event"] == 2).all()


def test_panel_prepaid_early():
    df = pd.DataFrame([_loan(3, "2015-01-01", 36, 2, "prepaid_early")])
    p = build_panel(df)
    assert len(p) == 2
    assert (p.loc[p["t"] == 2, "event"] == 3).all()


def test_panel_censored():
    df = pd.DataFrame([_loan(4, "2015-01-01", 60, 20, "censored")])
    p = build_panel(df)
    assert len(p) == 20
    assert (p["event"] == 0).all()


def test_panel_caps_at_term():
    df = pd.DataFrame([_loan(5, "2015-01-01", 36, 40, "censored")])
    p = build_panel(df)
    assert len(p) == 36


def test_panel_summary_shape():
    df = pd.DataFrame([
        _loan(1, "2015-01-01", 36, 8, "default", "2015-09-01"),
        _loan(2, "2015-01-01", 36, 14, "prepaid"),
        _loan(3, "2015-01-01", 36, 2, "prepaid_early"),
        _loan(4, "2015-01-01", 60, 20, "censored"),
    ])
    p = build_panel(df)
    s = panel_summary(p)
    assert s["n_at_risk"].sum() == len(p)
    assert s["n_default"].sum() == 1
    assert s["n_prepaid"].sum() == 1
    assert s["n_prepaid_early"].sum() == 1
    for col in ["h_default", "h_prepaid", "h_prepaid_early"]:
        assert (s[col] >= 0).all() and (s[col] <= 1).all()


def test_attach_features():
    actuals = pd.DataFrame([{"id": 1, "term_months": 36, "start_month": pd.Timestamp("2015-01-01")}])
    orig = pd.DataFrame([{"id": 1, "term_months": 36, "grade": "A", "int_rate": 8.0,
                          "dti": 10.0, "fico_range_low": 750.0, "annual_inc": 80000.0,
                          "revol_util": 20.0, "home_ownership": "OWN",
                          "purpose": "car"}])
    out = attach_features(actuals, orig)
    assert "grade" in out.columns
    assert "term_months" in out.columns
    assert out["term_months"].iloc[0] == 36
    assert out["grade"].iloc[0] == "A"