import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path

OUT = Path(r'D:\CREDITFLOW\docs')
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

df = pd.read_csv(r'D:\CREDITFLOW\cpp\mc_distribution.csv')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Left: Loss distribution
ax1.hist(df['loss'] / 1e9, bins=40, color='#1f77b4', alpha=0.75, edgecolor='black', linewidth=0.5)
ax1.axvline(1.070, color='#d62728', linewidth=2.5, linestyle='--', label='Actual ($1.070B)')
ax1.axvline(df['loss'].mean() / 1e9, color='#2ca02c', linewidth=2.5,
            label=f'MC Mean (${df["loss"].mean()/1e9:.3f}B)')
ax1.set_xlabel('Portfolio Loss ($ billions)')
ax1.set_ylabel('Frequency')
ax1.set_title('Monte Carlo Loss Distribution\n(1,000 simulations, 420,616 loans)', fontweight='bold')
ax1.legend(frameon=False, loc='upper right')
ax1.grid(alpha=0.3, axis='y')

# Right: Default rate distribution
ax2.hist(df['default_rate'], bins=40, color='#ff7f0e', alpha=0.75, edgecolor='black', linewidth=0.5)
ax2.axvline(17.95, color='#d62728', linewidth=2.5, linestyle='--', label='Actual (17.95%)')
ax2.axvline(df['default_rate'].mean(), color='#2ca02c', linewidth=2.5,
            label=f'MC Mean ({df["default_rate"].mean():.2f}%)')
ax2.set_xlabel('Default Rate (%)')
ax2.set_ylabel('Frequency')
ax2.set_title('Monte Carlo Default Rate Distribution\n(1,000 simulations)', fontweight='bold')
ax2.legend(frameon=False, loc='upper right')
ax2.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(OUT / 'mc_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved {OUT / 'mc_distribution.png'}")