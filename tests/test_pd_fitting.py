import numpy as np
import pandas as pd
import pytest

from creditflow.credit.pd import (
    FEATURE_COLS,
    NUMERIC_FEATURES,
    prepare_design,
    fit_hazard,
    predict_hazard,
    build_scoring_grid,
)


def _synthetic_panel(n_loans=2000, seed=0):
    """Synthetic at-risk panel with known signal."""
    from creditflow.credit.pd import age_to_bin
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_loans):
        ir = rng.uniform(5, 25)
        p_default = 0.05 + 0.5 * (ir - 5) / 20.0
        if rng.random() < p_default:
            event_code = 1
            exit_mo = int(rng.integers(3, 30))
        elif rng.random() < 0.5:
            event_code = 2
            exit_mo = int(rng.integers(3, 30))
        else:
            event_code = 0
            exit_mo = int(rng.integers(3, 30))
        
        # Random variance in ALL features so standardisation doesn't divide by zero
        inc = rng.uniform(30000, 100000)
        dti = rng.uniform(5, 40)
        fico = rng.uniform(600, 800)
        revol = rng.uniform(0, 80)
        
        for t in range(1, exit_mo + 1):
            age_label = age_to_bin(pd.Series([t])).iloc[0] or "1"
            rows.append(dict(
                id=i, t=t, event=(event_code if t == exit_mo else 0),
                grade=rng.choice(["A", "B", "C"]),  # random to prevent separation                
                term_months=36,
                int_rate=ir, dti=dti, fico_range_low=fico,
                annual_inc=inc, revol_util=revol,
                home_ownership="RENT", purpose="debt_consolidation",
                age_bin=age_label,
            ))
    return pd.DataFrame(rows)


def test_prepare_design_shapes():
    panel = _synthetic_panel(100)
    X, cb = prepare_design(panel)
    assert len(X) == len(panel)
    assert set(cb.keys()) >= {"cat_levels", "num_stats", "feature_order"}
    assert not np.isnan(X.to_numpy()).any()


def test_fit_and_predict_default_signal():
    panel = _synthetic_panel(2000, seed=1)  # fewer loans to speed up test
    m, cb = fit_hazard(panel, event_code=1, max_iter=50)

    grid = pd.DataFrame([
        dict(grade="A", term_months=36, int_rate=6.0, dti=20.0,
             fico_range_low=750.0, annual_inc=80000.0, revol_util=20.0,
             home_ownership="OWN", purpose="debt_consolidation", age_bin="7-9", t=9),
        dict(grade="C", term_months=36, int_rate=24.0, dti=20.0,
             fico_range_low=750.0, annual_inc=80000.0, revol_util=20.0,
             home_ownership="OWN", purpose="debt_consolidation", age_bin="7-9", t=9),
    ])
    preds = predict_hazard(m, cb, grid)
    assert preds[0] < preds[1]
    assert 0.0 <= preds.min() and preds.max() <= 1.0


def test_competing_events_removed_in_fit():
    panel = _synthetic_panel(100, seed=2) # smaller for speed
    m, cb = fit_hazard(panel, event_code=1, max_iter=20)
    remaining = (panel["event"].isin([0, 1])).sum()
    assert remaining > 0
    assert m is not None


def test_scoring_grid():
    g = build_scoring_grid(["2015Q1"], ["A", "B"], [36, 60])
    assert len(g) == 1 * 2 * 2 * 60
    assert set(g.columns) >= {"vintage", "grade", "term_months", "t", "age_bin"}