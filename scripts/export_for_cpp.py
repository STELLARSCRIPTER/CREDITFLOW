import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import pandas as pd
from creditflow.data.loader import load_origination
from creditflow.credit.pd import attach_features
from creditflow.portfolio.vintages import assign_vintage

def main():
    print("Preparing data for C++ Backtest...")
    
    # 1. Export Hazards (Predicted)
    hazards = pd.read_parquet(r'D:\CREDITFLOW\data\hazard_surfaces.parquet')
    # We only need a specific subset for the C++ engine to keep it fast
    # Let's export 2015 vintage hazards
    h_2015 = hazards[hazards['vintage'].str.startswith('2015')]
    h_2015.to_csv(r'D:\CREDITFLOW\cpp\hazards_2015.csv', index=False)
    print(f"  Exported {len(h_2015):,} hazard rows")

    # 2. Export Actuals (Ground Truth)
    a = load_origination(nrows=600000)
    act = pd.read_parquet(r'D:\CREDITFLOW\data\actuals.parquet')
    enriched = assign_vintage(attach_features(act, a))
    
    # We only test on the 2015 vintage to match the hazards
    pool = enriched[enriched['vintage'].str.startswith('2015')].copy()
    
    # Keep only what C++ needs to save space
    pool = pool[['id', 'vintage', 'grade', 'term_months', 'funded_amnt', 'int_rate', 'terminal_event', 'months_observed']]
    pool.to_csv(r'D:\CREDITFLOW\cpp\actuals_2015.csv', index=False)
    print(f"  Exported {len(pool):,} actual loan rows")

if __name__ == "__main__":
    main()