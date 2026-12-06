import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import joblib
import pandas as pd

models_dir = r'D:\CREDITFLOW\data\models'

for name in ["default", "prepaid", "prepaid_early"]:
    m, cb = joblib.load(fr'{models_dir}\{name}.joblib')
    coefs = pd.Series(m.coef_[0], index=cb['feature_order'])
    
    print(f"\n========= {name.upper()} HAZARD =========")
    print(f"Intercept: {m.intercept_[0]:.4f}")
    print("\nTop 8 positive drivers (↑ hazard):")
    print(coefs.sort_values(ascending=False).head(8).to_string())
    print("\nTop 8 negative drivers (↓ hazard):")
    print(coefs.sort_values().head(8).to_string())