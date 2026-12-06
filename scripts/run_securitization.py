import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import pandas as pd
import numpy as np

from creditflow.data.loader import load_origination
from creditflow.credit.pd import attach_features
from creditflow.portfolio.vintages import assign_vintage
from creditflow.securitization.structure import run_full_securitization
from creditflow.securitization.waterfall import compute_tranche_summary

def main():
    print("--- LOADING DATA ---")
    a = load_origination(nrows=600000)
    act = pd.read_parquet(r'D:\CREDITFLOW\data\actuals.parquet')
    enriched = assign_vintage(attach_features(act, a))
    
    hazards = pd.read_parquet(r'D:\CREDITFLOW\data\hazard_surfaces.parquet')
    
    # 1. Build the 2015 Pool (Q1 to Q4)
    # We use the initial funded_amnt for the pool balance
    vintages = ["2015Q1", "2015Q2", "2015Q3", "2015Q4"]
    pool = enriched[enriched['vintage'].isin(vintages)].copy()
    
    # We only need a representative sample for the structure to save RAM
    # The full 2015 pool has ~100k loans, let's scale it to exactly 10,000 loans 
    # to simulate a $200M ABS deal.
    np.random.seed(42)
    pool_sample = pool.sample(n=10000, replace=True).copy()
    
    # Assign new unique IDs to the sample (because we sampled with replacement)
    pool_sample['id'] = range(1, len(pool_sample) + 1)
    
    total_pool_balance = pool_sample['funded_amnt'].sum()
    print(f"\nPool built: {len(pool_sample):,} loans")
    print(f"Total Pool Balance: ${total_pool_balance:,.2f}")
    
    # 2. Run the Securitization
    results = run_full_securitization(pool_sample, hazards, lgd=0.9011)
    
    # 3. Print the Final Results
    summary = results['summary']
    
    print("\n--- TRANCHE SUMMARY ---")
    # Format columns for display
    summary_display = summary.copy()
    summary_display['initial_balance'] = summary_display['initial_balance'].map('${:,.0f}'.format)
    summary_display['final_balance'] = summary_display['final_balance'].map('${:,.0f}'.format)
    summary_display['total_interest'] = summary_display['total_interest'].map('${:,.0f}'.format)
    summary_display['total_principal'] = summary_display['total_principal'].map('${:,.0f}'.format)
    summary_display['total_loss'] = summary_display['total_loss'].map('${:,.0f}'.format)
    summary_display['loss_pct'] = summary_display['loss_pct'].map('{:.2%}'.format)
    summary_display['wal_months'] = summary_display['wal_months'].map('{:.1f}'.format)
    
    print(summary_display.to_string(index=False))

    # Save the detailed month-by-month flows for later charting
    results['pool_flows'].to_csv(r'D:\CREDITFLOW\data\pool_flows.csv', index=False)
    for name, df in results['flows'].items():
        df.to_csv(fr'D:\CREDITFLOW\data\{name}_flows.csv', index=False)
    print("\nSaved detailed flow CSVs to data/")

if __name__ == "__main__":
    main()