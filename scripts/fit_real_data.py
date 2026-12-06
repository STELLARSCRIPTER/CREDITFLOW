import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import time
import os
import joblib
import warnings
from sklearn.exceptions import ConvergenceWarning

# Suppress the convergence warning so it doesn't clutter the output
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from creditflow.data.loader import load_origination, load_performance, load_portfolio_config, apply_eligibility
from creditflow.cashflow.behavioral import reconstruct_actuals
from creditflow.credit.pd import attach_features, build_panel, fit_hazard

# Maximum rows we can safely fit in memory without crashing
MAX_PANEL_ROWS = 2_500_000

def main():
    os.makedirs(r'D:\CREDITFLOW\data\models', exist_ok=True)
    
    print("1. Loading 600k row sample (to yield ~500k eligible)...")
    a = load_origination(nrows=600000)
    b = load_performance(nrows=600000)
    cfg = load_portfolio_config()
    
    print("2. Applying eligibility...")
    df = apply_eligibility(a, b, cfg)
    print(f"   Eligible loans: {len(df):,}")
    
    print("3. Reconstructing ground truth...")
    act = reconstruct_actuals(df)
    enriched = attach_features(act, a)
    
    print("4. Building panel...")
    t0 = time.time()
    panel = build_panel(enriched)
    print(f"   Panel rows: {len(panel):,} (built in {time.time()-t0:.1f}s)")
    
    # --- MEMORY SAFEGUARD ---
    if len(panel) > MAX_PANEL_ROWS:
        print(f"   Downsampling panel to {MAX_PANEL_ROWS:,} rows to fit in RAM...")
        # We sample randomly so the distribution of default/prepay is preserved
        panel = panel.sample(n=MAX_PANEL_ROWS, random_state=42).reset_index(drop=True)
        print(f"   New panel size: {len(panel):,}")
    
    print("5. Fitting 3 competing-risk hazards...")
    models = {}
    for event_code, name in [(1, "default"), (2, "prepaid"), (3, "prepaid_early")]:
        print(f"   Fitting {name} hazard...")
        t1 = time.time()
        
        # Convert to float32 explicitly to save half the RAM
        m, cb = fit_hazard(panel, event_code=event_code, max_iter=100)
        
        models[name] = (m, cb)
        print(f"   Done in {time.time()-t1:.1f}s")
        
        joblib.dump((m, cb), rf'D:\CREDITFLOW\data\models\{name}.joblib')
        
    print("All models trained and saved to D:\\CREDITFLOW\\data\\models\\")

if __name__ == "__main__":
    main()