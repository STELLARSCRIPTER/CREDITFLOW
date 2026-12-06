import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import time
import joblib
import pandas as pd
import numpy as np

from creditflow.data.loader import load_origination, load_portfolio_config
from creditflow.credit.pd import attach_features, age_to_bin, predict_hazard
from creditflow.portfolio.vintages import assign_vintage

# Process 1 million rows at a time to stay within RAM limits
CHUNK_SIZE = 1_000_000

def main():
    print("1. Loading 500k real loans...")
    a = load_origination(nrows=600000)
    cfg = load_portfolio_config()
    
    act = pd.read_parquet(r'D:\CREDITFLOW\data\actuals.parquet')
    enriched = attach_features(act, a)
    enriched = assign_vintage(enriched)
    
    scoring_df = enriched[['id', 'start_month', 'term_months', 'vintage', 
                           'grade', 'int_rate', 'dti', 'fico_range_low', 
                           'annual_inc', 'revol_util', 'home_ownership', 'purpose']].copy()
    
    print(f"   Scoring on {len(scoring_df):,} loans...")

    print("2. Loading trained hazard models...")
    models = {}
    for name in ["default", "prepaid", "prepaid_early"]:
        models[name] = joblib.load(fr'D:\CREDITFLOW\data\models\{name}.joblib')

    print("3. Expanding and predicting in chunks...")
    
    all_results = []
    
    for t in range(1, 61):
        # 1. Get loans active this month
        chunk = scoring_df[scoring_df['term_months'] >= t].copy()
        if len(chunk) == 0:
            continue
            
        chunk['age_month'] = t
        chunk['age_bin'] = age_to_bin(chunk['age_month']).astype("category")

        # 2. Predict in sub-batches to avoid memory spikes
        for start in range(0, len(chunk), CHUNK_SIZE):
            batch = chunk.iloc[start:start+CHUNK_SIZE].copy()
            
            for name in ["default", "prepaid", "prepaid_early"]:
                m, cb = models[name]
                batch[f'h_{name}'] = predict_hazard(m, cb, batch)
            
            # 3. Average this batch immediately
            batch_surfaces = batch.groupby(
                ['vintage', 'grade', 'term_months', 'age_month', 'age_bin'], 
                observed=True
            )[['h_default', 'h_prepaid', 'h_prepaid_early']].mean().reset_index()
            
            all_results.append(batch_surfaces)

    print("4. Combining results...")
    # Combine all chunks
    surfaces = pd.concat(all_results, ignore_index=True)
    
    # Re-aggregate to handle cases where a cohort was split across batches
    surfaces = surfaces.groupby(
        ['vintage', 'grade', 'term_months', 'age_month', 'age_bin'], 
        observed=True
    )[['h_default', 'h_prepaid', 'h_prepaid_early']].mean().reset_index()

    print("\n--- Sample Hazard Surface (2015Q1, Grade C, 36-month) ---")
    sample = surfaces[(surfaces['vintage']=='2015Q1') & (surfaces['grade']=='C') & (surfaces['term_months']==36)]
    print(sample.head(15).to_string(index=False))

    out_path = r'D:\CREDITFLOW\data\hazard_surfaces.parquet'
    surfaces.to_parquet(out_path, index=False)
    print(f"\nSaved {len(surfaces):,} cohort-age rows to {out_path}")

if __name__ == "__main__":
    main()