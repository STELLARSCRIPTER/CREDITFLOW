import sys
sys.path.insert(0, r'D:\CREDITFLOW\src')
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def main():
    print("Loading waterfall outputs...")
    # We load the files we saved at the end of the securitization script
    senior = pd.read_csv(r'D:\CREDITFLOW\data\senior_flows.csv')
    mezz = pd.read_csv(r'D:\CREDITFLOW\data\mezz_flows.csv')
    equity = pd.read_csv(r'D:\CREDITFLOW\data\equity_flows.csv')
    
    # Create a 2-row subplot: Top for Balances, Bottom for Cash Flows
    fig = make_subplots(
        rows=2, cols=1, 
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Tranche Outstanding Balances", "Monthly Cash Distributions (Principal + Interest)")
    )

    # --- 1. Top Plot: Outstanding Balances ---
    fig.add_trace(go.Scatter(x=senior['month'], y=senior['senior_balance'], 
                             name="Senior Balance", line=dict(color='blue', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=mezz['month'], y=mezz['mezz_balance'], 
                             name="Mezz Balance", line=dict(color='orange', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=equity['month'], y=equity['equity_balance'], 
                             name="Equity Balance", line=dict(color='red', width=2)), row=1, col=1)

    # --- 2. Bottom Plot: Monthly Cash Flows ---
    # Total Pool Collections (Interest + Principal + Recovery)
    fig.add_trace(go.Bar(x=senior['month'], y=senior['total_principal'] + senior['total_interest'],
                         name="Total Pool Cash", marker_color='lightgrey', opacity=0.5), row=2, col=1)
    
    # Senior Distributions
    fig.add_trace(go.Bar(x=senior['month'], y=senior['senior_interest'] + senior['senior_principal'],
                         name="Senior Cash", marker_color='blue'), row=2, col=1)
    
    # Mezz Distributions
    fig.add_trace(go.Bar(x=mezz['month'], y=mezz['mezz_interest'] + mezz['mezz_principal'],
                         name="Mezz Cash", marker_color='orange'), row=2, col=1)
    
    # Losses (as negative bars)
    fig.add_trace(go.Bar(x=equity['month'], y=-(equity['equity_loss'] + equity['mezz_loss'] + equity['senior_loss']),
                         name="Credit Losses", marker_color='red'), row=2, col=1)

    # Formatting
    fig.update_layout(
        title_text="CREDITFLOW: 2015 Vintage Securitization Waterfall",
        barmode='group',
        height=800,
        template="plotly_white",
        hovermode="x unified"
    )
    
    # Axis formatting
    fig.update_yaxes(title_text="Outstanding Balance ($)", row=1, col=1)
    fig.update_yaxes(title_text="Monthly Cash Flow ($)", row=2, col=1)
    fig.update_xaxes(title_text="Month", row=2, col=1)

    # Save to HTML
    out_path = r'D:\CREDITFLOW\waterfall_dashboard.html'
    fig.write_html(out_path)
    print(f"\nSaved interactive dashboard to {out_path}")
    print("Double-click this file in your file explorer to open it in your browser!")

if __name__ == "__main__":
    main()