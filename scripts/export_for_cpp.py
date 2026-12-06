import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import pandas as pd
from creditflow.data.loader import load_origination
from creditflow.credit.pd import attach_features
from creditflow.portfolio.vintages import assign_vintage

def main():
    print("Preparing data for C++ Backtest...")
    
    hazards = pd.read_parquet(r'D:\CREDITFLOW\data\hazard_surfaces.parquet')
    h_2015 = hazards[hazards['vintage'].str.startswith('2015')]
    h_2015.to_csv(r'D:\CREDITFLOW\cpp\hazards_2015.csv', index=False)
    print(f"  Exported {len(h_2015):,} hazard rows")

    a = load_origination(nrows=600000)
    act = pd.read_parquet(r'D:\CREDITFLOW\data\actuals.parquet')
    enriched = assign_vintage(attach_features(act, a))
    
    pool = enriched[enriched['vintage'].str.startswith('2015')].copy()
    
    # Compute default_age for defaulted loans (from default_month - start_month)
    pool['default_age'] = (
        (pd.to_datetime(pool['default_month']) - pd.to_datetime(pool['start_month']))
        .dt.days / 30.4375
    ).round().fillna(-1).astype(int)
    
    pool = pool[[
        'id', 'vintage', 'grade', 'term_months', 'funded_amnt', 'int_rate',
        'terminal_event', 'months_observed', 'default_age',
        'exposure_at_default', 'recovery_amount'
    ]].copy()
    pool['exposure_at_default'] = pool['exposure_at_default'].fillna(0.0)
    pool['recovery_amount'] = pool['recovery_amount'].fillna(0.0)

    pool.to_csv(r'D:\CREDITFLOW\cpp\actuals_2015.csv', index=False)
    print(f"  Exported {len(pool):,} rows (now includes default_age)")
    print(f"  Defaulted loans with valid default_age: {(pool['default_age'] > 0).sum():,}")

if __name__ == "__main__":
    main()