import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import pandas as pd

from creditflow.data.loader import load_origination
from creditflow.credit.pd import attach_features
from creditflow.portfolio.vintages import assign_vintage
from creditflow.credit.lgd import compute_loan_lgd, aggregate_lgd

def main():
    print("Loading origination + actuals...")
    a = load_origination(nrows=600000)
    act = pd.read_parquet(r'D:\CREDITFLOW\data\actuals.parquet')
    enriched = assign_vintage(attach_features(act, a))
    
    loan_lgd = compute_loan_lgd(enriched)

    print("Filtering to mature vintages (2013Q1 to 2015Q4)...")
    mature_vintages = [
        "2013Q1", "2013Q2", "2013Q3", "2013Q4",
        "2014Q1", "2014Q2", "2014Q3", "2014Q4",
        "2015Q1", "2015Q2", "2015Q3", "2015Q4"
    ]
    mature_lgd = loan_lgd[loan_lgd['vintage'].isin(mature_vintages)].copy()
    print(f"  Mature defaulted loans: {len(mature_lgd):,}")

    print("\n--- Mature LGD by Grade ---")
    by_grade = aggregate_lgd(mature_lgd, group_cols=["grade"])
    print(by_grade[["grade", "n_defaults", "lgd_weighted"]].to_string(index=False))

    # Calculate the overall portfolio-level LGD
    total_ead = mature_lgd["exposure_at_default"].sum()
    total_rec = mature_lgd["recovery_amount"].sum()
    portfolio_lgd = 1.0 - (total_rec / total_ead)

    print(f"\n--- Portfolio-Level LGD (EAD-Weighted) ---")
    print(f"  Total EAD: ${total_ead:,.0f}")
    print(f"  Total Recovered: ${total_rec:,.0f}")
    print(f"  ** Final LGD Assumption: {portfolio_lgd:.4f} ({portfolio_lgd*100:.2f}%) **")

    # Save a simplified surface for the waterfall
    # We will store the exact LGD per grade, just in case we want it later.
    out_df = by_grade[["grade", "lgd_weighted"]].copy()
    out_df["lgd_portfolio"] = portfolio_lgd
    
    out_path = r'D:\CREDITFLOW\data\lgd_mature_surface.parquet'
    out_df.to_parquet(out_path, index=False)
    print(f"\nSaved final LGD assumptions to {out_path}")

if __name__ == "__main__":
    main()