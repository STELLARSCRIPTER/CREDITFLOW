import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import pandas as pd

from creditflow.data.loader import load_origination, load_portfolio_config
from creditflow.credit.pd import attach_features
from creditflow.portfolio.vintages import assign_vintage
from creditflow.credit.lgd import (
    compute_loan_lgd,
    aggregate_lgd,
    summary_by_grade,
    summary_by_vintage,
)

def main():
    print("Loading origination + actuals...")
    a = load_origination(nrows=600000)  # has grade, term_months
    act = pd.read_parquet(r'D:\CREDITFLOW\data\actuals.parquet')
    
    # Merge Layer A features (grade, term_months) onto actuals
    enriched = attach_features(act, a)
    
    # Add vintage (derived from start_month)
    enriched = assign_vintage(enriched)
    
    print(f"  Total loans: {len(enriched):,}")
    print(f"  Columns available: {sorted(enriched.columns.tolist())}")

    print("\nComputing per-loan LGD...")
    loan_lgd = compute_loan_lgd(enriched)
    print(f"  Defaulted loans with valid EAD: {len(loan_lgd):,}")
    print(f"  Mean LGD:   {loan_lgd['lgd'].mean():.4f}")
    print(f"  Median LGD: {loan_lgd['lgd'].median():.4f}")

    print("\n--- LGD by grade (weighted by EAD) ---")
    by_grade = summary_by_grade(loan_lgd)
    print(by_grade.to_string(index=False))

    print("\n--- LGD by vintage (top 15 by default count) ---")
    # Build directly in one pass to avoid merge pitfalls
    vintage_stats = loan_lgd.groupby("vintage", observed=True).agg(
        n_defaults=("id", "size"),
        ead_total=("exposure_at_default", "sum"),
        recovery_total=("recovery_amount", "sum"),
    ).reset_index()
    vintage_stats["lgd_weighted"] = (
        1.0 - vintage_stats["recovery_total"] / vintage_stats["ead_total"]
    ).clip(0.0, 1.0)
    vintage_stats = vintage_stats.sort_values("n_defaults", ascending=False).head(15)
    print(vintage_stats.to_string(index=False))

    print("\nAggregating for waterfall (grade × vintage × term)...")
    lgd_surface = aggregate_lgd(loan_lgd, group_cols=["grade", "vintage", "term_months"])
    out = r'D:\CREDITFLOW\data\lgd_surfaces.parquet'
    lgd_surface.to_parquet(out, index=False)
    print(f"  Saved {len(lgd_surface):,} rows to {out}")

if __name__ == "__main__":
    main()