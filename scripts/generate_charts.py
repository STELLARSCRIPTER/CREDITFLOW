import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path

# Output folder
OUT = Path(r'D:\CREDITFLOW\docs')
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def chart_vintage_curves():
    """Cumulative default by vintage, month 0-60."""
    print("Chart 1: vintage cumulative default curves...")
    cur = pd.read_csv(r'D:\CREDITFLOW\data\vintage_cum_default.csv', index_col=0)
    # cur has columns m6, m12, ... m60, index = vintage

    # Pick the well-matured vintages for clarity
    chosen = ['2007Q4', '2008Q4', '2010Q1', '2012Q2', '2014Q2', '2015Q4']
    horizons = [6, 12, 18, 24, 36, 48, 60]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#d62728', '#ff7f0e', '#bcbd22', '#2ca02c', '#1f77b4', '#9467bd']

    for i, v in enumerate(chosen):
        if v not in cur.index:
            continue
        vals = [cur.loc[v, f'm{h}'] for h in horizons if f'm{h}' in cur.columns]
        ax.plot(horizons[:len(vals)], [x * 100 for x in vals],
                marker='o', linewidth=2, label=v, color=colors[i])

    ax.set_xlabel('Months Since Origination')
    ax.set_ylabel('Cumulative Default Rate (%)')
    ax.set_title('LendingClub Cumulative Default by Vintage\n(Selected vintages, realised outcome)', fontweight='bold')
    ax.legend(loc='lower right', frameon=False)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / 'vintage_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {OUT / 'vintage_curves.png'}")


def chart_backtest():
    """Predicted vs actual defaults and prepayments."""
    print("Chart 2: backtest predicted vs actual...")

    metrics = ['Default Rate', 'Prepayment Rate']
    actual = [17.95, 49.98]
    predicted = [18.77, 50.63]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax.bar(x - width/2, actual, width, label='Actual', color='#2ca02c')
    bars2 = ax.bar(x + width/2, predicted, width, label='Predicted', color='#1f77b4')

    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1, f'{h:.2f}%',
                    ha='center', fontsize=10, fontweight='bold')

    ax.set_ylabel('Rate (%)')
    ax.set_title('Backtest: Predicted vs Actual Outcomes\n(420,616 loans, 2015 vintages)',
                 fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(frameon=False)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylim(0, 60)
    ax.grid(alpha=0.3, axis='y')

    # Annotate the errors
    ax.text(0, 55, 'Error: +0.82 pp', ha='center', fontsize=9, color='#d62728', fontweight='bold')
    ax.text(1, 55, 'Error: +0.65 pp', ha='center', fontsize=9, color='#d62728', fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUT / 'backtest_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {OUT / 'backtest_comparison.png'}")


def chart_waterfall():
    """Tranche balances and losses over time."""
    print("Chart 3: waterfall tranche balances and losses...")
    senior = pd.read_csv(r'D:\CREDITFLOW\data\senior_flows.csv')
    mezz = pd.read_csv(r'D:\CREDITFLOW\data\mezz_flows.csv')
    equity = pd.read_csv(r'D:\CREDITFLOW\data\equity_flows.csv')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                                     gridspec_kw={'height_ratios': [2, 1]})

    # Top: tranche balances
    ax1.plot(senior['month'], senior['senior_balance'] / 1e6, label='Senior',
             color='#1f77b4', linewidth=2.5)
    ax1.plot(mezz['month'], mezz['mezz_balance'] / 1e6, label='Mezzanine',
             color='#ff7f0e', linewidth=2.5)
    ax1.plot(equity['month'], equity['equity_balance'] / 1e6, label='Equity',
             color='#d62728', linewidth=2.5)
    ax1.set_ylabel('Outstanding Balance ($ millions)')
    ax1.set_title('CREDITFLOW 2015-Vintage Securitisation: Tranche Performance',
                  fontweight='bold')
    ax1.legend(frameon=False, loc='upper right')
    ax1.grid(alpha=0.3)

    # Bottom: monthly losses
    monthly_loss = equity['equity_loss'] + equity['mezz_loss'] + equity['senior_loss']
    ax2.bar(equity['month'], monthly_loss / 1e6, color='#d62728', alpha=0.7,
            label='Monthly Credit Losses')
    ax2.set_ylabel('Loss ($ millions)')
    ax2.set_xlabel('Month')
    ax2.legend(frameon=False, loc='upper right')
    ax2.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(OUT / 'waterfall_balances.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved {OUT / 'waterfall_balances.png'}")


if __name__ == "__main__":
    chart_vintage_curves()
    chart_backtest()
    chart_waterfall()
    print("\nAll charts saved to docs/")