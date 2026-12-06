"""Discrete-time competing-risks hazard panel and fitting.

Time axis: loan age in months (1..term_months).
Age bins: 14 bins: months 1, 2, 3, 4-6, 7-9, 10-12, 13-18, 19-24,
25-30, 31-36, 37-42, 43-48, 49-54, 55-60.

Event codes:
  0 = no exit (censored / still running)
  1 = default
  2 = prepaid (slow, age >= 3)
  3 = prepaid_early (lump-sum, age < 3)

Fitting: three separate binary logistic regressions (one per exit type),
each against the at-risk population. Proper competing-risks discipline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AGE_BIN_EDGES = [
    (1, 1), (2, 2), (3, 3), (4, 6), (7, 9), (10, 12), (13, 18),
    (19, 24), (25, 30), (31, 36), (37, 42), (43, 48), (49, 54), (55, 60),
]
AGE_BIN_LABELS = [
    "1", "2", "3", "4-6", "7-9", "10-12", "13-18",
    "19-24", "25-30", "31-36", "37-42", "43-48", "49-54", "55-60",
]

FEATURE_COLS = [
    "grade", "term_months", "int_rate", "dti", "fico_range_low",
    "annual_inc", "revol_util", "home_ownership", "purpose",
]

CATEGORICAL_FEATURES = ["grade", "home_ownership", "purpose"]
NUMERIC_FEATURES = ["term_months", "int_rate", "dti", "fico_range_low",
                    "log_annual_inc", "revol_util"]

EVENT_NAMES = {1: "default", 2: "prepaid", 3: "prepaid_early"}


def age_to_bin(age: pd.Series) -> pd.Series:
    a = pd.to_numeric(age, errors="coerce")
    out = pd.Series(pd.NA, index=a.index, dtype="object")
    for (lo, hi), label in zip(AGE_BIN_EDGES, AGE_BIN_LABELS):
        out[a.between(lo, hi)] = label
    return out


def build_panel(df_loans: pd.DataFrame) -> pd.DataFrame:
    """Build the at-risk loan-month panel."""
    need = {"id", "term_months", "start_month", "months_observed",
            "terminal_event", "default_month", *FEATURE_COLS}
    missing = need - set(df_loans.columns)
    if missing:
        raise KeyError(f"build_panel: missing columns {sorted(missing)}")

    base = df_loans.copy()
    base["term_months"] = pd.to_numeric(base["term_months"], errors="coerce").astype("Int16")
    base["months_observed"] = pd.to_numeric(base["months_observed"], errors="coerce").astype("Int16")

    def_months = (
        (pd.to_datetime(base["default_month"]) - pd.to_datetime(base["start_month"]))
        .dt.days / 30.4375
    ).round().astype("Int16")
    base["default_age"] = def_months

    ev = base["terminal_event"].astype(str)
    is_default       = ev.eq("default")
    is_prepaid       = ev.eq("prepaid")
    is_prepaid_early = ev.eq("prepaid_early")

    exit_age = pd.Series(pd.NA, index=base.index, dtype="Int16")
    exit_age[is_default]       = base.loc[is_default, "default_age"]
    exit_age[is_prepaid]       = base.loc[is_prepaid, "months_observed"]
    exit_age[is_prepaid_early] = base.loc[is_prepaid_early, "months_observed"]

    t_max = pd.Series(
        np.minimum(
            base["term_months"].astype("float64"),
            base["months_observed"].astype("float64"),
        ),
        index=base.index,
    )
    t_max = t_max.where(~exit_age.notna(), exit_age.astype("float64"))
    t_max = t_max.fillna(0).astype(int)

    keep = t_max > 0
    base = base.loc[keep].reset_index(drop=True)
    t_max = t_max.loc[keep].reset_index(drop=True)
    exit_age = exit_age.loc[keep].reset_index(drop=True)
    is_default = is_default.loc[keep].reset_index(drop=True)
    is_prepaid = is_prepaid.loc[keep].reset_index(drop=True)
    is_prepaid_early = is_prepaid_early.loc[keep].reset_index(drop=True)

    ids, ts, loan_idx = [], [], []
    for i in range(len(base)):
        n = int(t_max.iloc[i])
        if n <= 0:
            continue
        ids.extend([base.at[i, "id"]] * n)
        ts.extend(range(1, n + 1))
        loan_idx.extend([i] * n)

    panel = pd.DataFrame({
        "id": ids,
        "t": np.asarray(ts, dtype="int16"),
        "_loan_idx": np.asarray(loan_idx, dtype="int32"),
    })

    ea_np = exit_age.astype("float64").to_numpy()
    is_def_np = is_default.to_numpy()
    is_pre_np = is_prepaid.to_numpy()
    is_early_np = is_prepaid_early.to_numpy()

    t_np = panel["t"].to_numpy()
    idx_np = panel["_loan_idx"].to_numpy()

    ea_per_row = ea_np[idx_np]
    ev_np = np.zeros(len(panel), dtype="int8")
    hit = (~np.isnan(ea_per_row)) & (t_np == ea_per_row)
    ev_np[hit & is_def_np[idx_np]]   = 1
    ev_np[hit & is_pre_np[idx_np]]   = 2
    ev_np[hit & is_early_np[idx_np]] = 3
    panel["event"] = ev_np

    feats = base[FEATURE_COLS].reset_index(drop=True)
    panel = panel.join(feats.iloc[idx_np].reset_index(drop=True), how="left")

    panel["age_bin"] = age_to_bin(panel["t"]).astype("category")

    panel = panel.drop(columns=["_loan_idx"])
    panel["t"] = panel["t"].astype("int16")
    panel["event"] = panel["event"].astype("int8")
    return panel


def panel_summary(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby("age_bin", observed=True)
    out = pd.DataFrame({
        "n_at_risk":       g.size(),
        "n_default":       g["event"].apply(lambda s: int((s == 1).sum())),
        "n_prepaid":       g["event"].apply(lambda s: int((s == 2).sum())),
        "n_prepaid_early": g["event"].apply(lambda s: int((s == 3).sum())),
    })
    out["h_default"]       = (out["n_default"]       / out["n_at_risk"]).round(5)
    out["h_prepaid"]       = (out["n_prepaid"]       / out["n_at_risk"]).round(5)
    out["h_prepaid_early"] = (out["n_prepaid_early"] / out["n_at_risk"]).round(5)
    return out


def attach_features(actuals: pd.DataFrame, origination: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in FEATURE_COLS if c not in actuals.columns]
    feats = origination[["id", *feat_cols]].copy()
    feats["id"] = feats["id"].astype("Int64")
    out = actuals.copy()
    out["id"] = out["id"].astype("Int64")
    return out.merge(feats, on="id", how="inner")


def prepare_design(panel: pd.DataFrame,
                   cat_levels: dict | None = None,
                   num_stats: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Build the design matrix (dense float32) + encode/codebook dict."""
    df = panel.copy()

    # Derived numeric
    df["log_annual_inc"] = np.log1p(df["annual_inc"].astype("float64").clip(lower=0))

    # Categorical: one-hot against fixed levels
    if cat_levels is None:
        cat_levels = {c: sorted(df[c].dropna().astype(str).unique().tolist())
                      for c in CATEGORICAL_FEATURES}
    cat_blocks = []
    for c in CATEGORICAL_FEATURES:
        levels = cat_levels[c]
        for lvl in levels:
            col = f"{c}={lvl}"
            cat_blocks.append(pd.Series((df[c].astype(str) == lvl).astype("float32"), name=col))
    cat_df = pd.concat(cat_blocks, axis=1) if cat_blocks else pd.DataFrame(index=df.index)

    # Numeric: standardise (guarding against zero-variance)
    num_cols = NUMERIC_FEATURES
    if num_stats is None:
        num_stats = {}
        for c in num_cols:
            mu = float(df[c].mean())
            sd = float(df[c].std(ddof=0))
            if sd < 1e-9:
                sd = 1.0
            num_stats[c] = (mu, sd)
            
    num_df = pd.DataFrame(index=df.index)
    for c in num_cols:
        mu, sd = num_stats[c]
        num_df[c] = ((df[c].astype("float64") - mu) / sd).astype("float32")
    num_df = num_df.fillna(0.0)

    # Age-bin dummies (drop the first bin as reference)
    age_dummies = pd.get_dummies(df["age_bin"], prefix="age", dtype="float32")
    if "age_1" in age_dummies.columns:
        age_dummies = age_dummies.drop(columns=["age_1"])

    X = pd.concat([num_df, cat_df, age_dummies], axis=1).astype("float32")
    codebook = {
        "cat_levels": cat_levels,
        "num_stats": num_stats,
        "age_columns": list(age_dummies.columns),
        "feature_order": list(X.columns),
    }
    return X, codebook


def fit_hazard(panel: pd.DataFrame,
               event_code: int,
               *,
               max_iter: int = 200,
               class_weight: str | None = None):
    """Fit P(event == event_code in month t | at risk, features) as logistic."""
    from sklearn.linear_model import LogisticRegression

    df = panel.copy()

    # Determine at-risk + exit indicator per row
    df["_is_target"] = (df["event"] == event_code).astype("int8")
    # Competing-event rows (other event codes) removed from this fit
    other_codes = [c for c in EVENT_NAMES if c != event_code]
    df = df[~df["event"].isin(other_codes)].copy()

    X, codebook = prepare_design(df)
    y = df["_is_target"].to_numpy()

    model = LogisticRegression(
        solver="saga",
        max_iter=max_iter,
        class_weight=class_weight,
    )
    model.fit(X.to_numpy(), y)

    codebook["feature_order"] = list(X.columns)
    codebook["event_code"] = event_code
    codebook["event_name"] = EVENT_NAMES[event_code]
    return model, codebook


def predict_hazard(model, codebook, scoring_frame: pd.DataFrame) -> np.ndarray:
    """Predict hazard per row of scoring_frame (must contain panel-like cols)."""
    X, _ = prepare_design(scoring_frame, cat_levels=codebook["cat_levels"],
                          num_stats=codebook["num_stats"])
    order = codebook["feature_order"]
    for c in order:
        if c not in X.columns:
            X[c] = 0.0
    X = X[order]
    scores = model.decision_function(X.to_numpy(dtype="float64"))
    return _sigmoid(scores)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-safe logistic sigmoid."""
    out = np.empty_like(x, dtype="float64")
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def build_scoring_grid(vintages: list[str],
                       grades: list[str],
                       terms: list[int],
                       ages: range = range(1, 61)) -> pd.DataFrame:
    """Cartesian scoring grid: vintage × grade × term × age 1..60."""
    rows = []
    for v in vintages:
        for g in grades:
            for term in terms:
                for t in ages:
                    rows.append(dict(vintage=v, grade=g, term_months=term, t=t,
                                     age_bin=age_to_bin(pd.Series([t])).iloc[0]))
    return pd.DataFrame(rows)


def hazard_surfaces(panel: pd.DataFrame,
                    models: dict,
                    scoring_grid: pd.DataFrame,
                    cohort_mean_numerics: dict) -> pd.DataFrame:
    """Given fitted models + a scoring grid, compute monthly hazards."""
    grid = scoring_grid.copy()
    for c in NUMERIC_FEATURES:
        if c != "log_annual_inc":
            grid[c] = cohort_mean_numerics.get(c, 0.0)
    grid["annual_inc"] = cohort_mean_numerics.get("annual_inc", 50000.0)
    grid["log_annual_inc"] = np.log1p(grid["annual_inc"])
    # Categorical placeholders (caller can override)
    grid["home_ownership"] = cohort_mean_numerics.get("home_ownership", "RENT")
    grid["purpose"] = cohort_mean_numerics.get("purpose", "debt_consolidation")

    for code, (model, cb) in models.items():
        grid[f"h_{EVENT_NAMES[code]}"] = predict_hazard(model, cb, grid)
    return grid