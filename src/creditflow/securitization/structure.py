"""Securitization structure — builds a pool and projects its cash flows.

This module bridges the credit model (PD/prepay/LGD) with the waterfall.
It takes a cohort of loans (e.g., 2015 vintage), applies the hazard surfaces
month-by-month, and generates pool-level cash flows (interest, principal,
recoveries, defaults) for the waterfall to distribute.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from creditflow.cashflow.contractual import build_schedule
from creditflow.securitization.tranche import build_standard_structure, Tranche
from creditflow.securitization.waterfall import run_waterfall, compute_tranche_summary
from creditflow.cashflow.contractual import LoanTerms, build_schedule

def project_pool_cashflows(
    loans: pd.DataFrame,
    hazards: pd.DataFrame,
    lgd: float = 0.9011
) -> pd.DataFrame:
    """Project monthly cash flows for the entire pool.
    
    loans: must contain id, vintage, grade, term_months, funded_amnt, int_rate.
    hazards: must contain vintage, grade, term_months, age_month, h_default, h_prepaid.
    lgd: the Loss Given Default assumption (defaults to our mature 90.11%).
    """
    # 1. Build the scheduled amortization for every loan
    schedules = []
    for _, row in loans.iterrows():
        terms = LoanTerms(
            principal=row['funded_amnt'],
            annual_apr=row['int_rate'],
            term_months=int(row['term_months'])
        )
        sched = build_schedule(terms)
        sched['id'] = row['id']
        sched['vintage'] = row['vintage']
        sched['grade'] = row['grade']
        sched['term_months'] = row['term_months']
        schedules.append(sched)
    
    # Combine all schedules into a giant panel
    pool_sched = pd.concat(schedules, ignore_index=True)
    
    # 2. Merge the hazards for each loan based on its cohort
    pool_sched = pool_sched.merge(
        hazards[['vintage', 'grade', 'term_months', 'age_month', 'h_default', 'h_prepaid']],
        left_on=['vintage', 'grade', 'term_months', 'period'],
        right_on=['vintage', 'grade', 'term_months', 'age_month'],
        how='left'
    )
    
    # Fill missing hazards with 0 (e.g., if a cohort has no data for a specific month)
    pool_sched['h_default'] = pool_sched['h_default'].fillna(0.0)
    pool_sched['h_prepaid'] = pool_sched['h_prepaid'].fillna(0.0)

    # 3. Simulate the survival of the pool month-by-month
    # We process period by period (months 1 to 60)
    months = sorted(pool_sched['period'].unique())
    
    pool_flows = []
    # Track surviving principal balance per loan
    active_loans = pool_sched[pool_sched['period'] == 1][['id', 'opening_balance']].set_index('id')['opening_balance'].to_dict()
    
    for t in months:
        # Get the active schedule for this month
        month_sched = pool_sched[pool_sched['period'] == t].copy()
        
        # Filter to only loans that are still alive
        month_sched = month_sched[month_sched['id'].isin(active_loans.keys())].copy()
        if month_sched.empty:
            break
            
        # Map the live balance (in case it was paid down early)
        month_sched['live_balance'] = month_sched['id'].map(active_loans)
        
        # Proportions (if a loan is still alive, its live balance equals opening)
        # For simplicity in projection, we assume all surviving loans pay their scheduled amounts.
        
        # Calculate cash flows
        # Interest = live_balance * (int_rate / 12)
        # Note: the schedule already has interest and principal, but it assumed full survival.
        # We apply the survival probabilities to determine if the loan pays or defaults.
        
        # Expected Defaults
        expected_defaults = month_sched['live_balance'] * month_sched['h_default']
        
        # Expected Prepayments (assume they pay off the live balance)
        expected_prepays = month_sched['live_balance'] * month_sched['h_prepaid']
        
        # Expected Survivors (pay scheduled principal + interest)
        expected_survivors = month_sched['live_balance'] - expected_defaults - expected_prepays
        
        # Interest collected = survivors pay interest + prepays pay accrued interest (simplified)
        # To be exact, we'd use the specific amortization, but we use the monthly rate.
        avg_rate = 0.14 # fallback, but we can calculate
        # We use the actual interest from the schedule proportional to survivors
        
        # Scheduled interest for survivors
        sched_interest = month_sched['interest'] * (expected_survivors / month_sched['opening_balance'].replace(0, 1))
        interest_collected = sched_interest.sum()
        
        # Scheduled principal for survivors
        sched_principal = month_sched['principal'] * (expected_survivors / month_sched['opening_balance'].replace(0, 1))
        principal_collected = sched_principal.sum()
        
        # Prepayments are full principal
        prepay_principal = expected_prepays.sum()
        
        # Recoveries from defaults (delayed by 6 months? We simplify: assume recovered immediately at LGD)
        # In reality, recovery takes months. We will place it immediately for now (or implement lag later).
        # We'll use the LGD to determine loss, so recovery = default_balance * (1 - LGD) is wrong. 
        # Default balance * LGD = loss. Recovery = default_balance * (1 - LGD).
        # Wait, earlier we said LGD = 90%, so recovery = 10% of defaulted balance.
        # So recovery_collected = expected_defaults * (1 - LGD)
        
        recovery_collected = expected_defaults.sum() * (1 - lgd)
        
        # Loss to the pool = expected_defaults * LGD
        # This is what the waterfall uses to allocate losses.
        
        # Update active balances for next month
        # For survivors, subtract scheduled principal (and prepayments)
        # For prepayers, balance becomes 0
        # For defaulters, balance becomes 0
        for idx, row in month_sched.iterrows():
            loan_id = row['id']
            if loan_id not in active_loans:
                continue
                
            live_bal = active_loans[loan_id]
            # Scheduled principal (survivor)
            surv_amount = max(0, live_bal - expected_defaults.loc[idx] - expected_prepays.loc[idx])
            sched_prin = row['principal'] * (surv_amount / row['opening_balance']) if row['opening_balance'] > 0 else 0
            
            new_bal = live_bal - sched_prin - expected_prepays.loc[idx] - expected_defaults.loc[idx]
            active_loans[loan_id] = max(0, new_bal)
        
        pool_flows.append({
            'month': t,
            'interest_collected': interest_collected,
            'principal_collected': principal_collected + prepay_principal,
            'recovery_collected': recovery_collected,
            'default_balance': expected_defaults.sum(),
            'pool_balance': sum(active_loans.values()),
            'lgd': lgd
        })
    
    return pd.DataFrame(pool_flows)


def run_full_securitization(
    loans: pd.DataFrame,
    hazards: pd.DataFrame,
    lgd: float = 0.9011
) -> dict:
    """End-to-end: project cash flows, build tranches, run waterfall, summarise."""
    
    print("1. Projecting pool cash flows...")
    pool_flows = project_pool_cashflows(loans, hazards, lgd=lgd)
    
    print(f"   Total pool cash flow months: {len(pool_flows)}")
    print(f"   Total interest: ${pool_flows['interest_collected'].sum():,.0f}")
    print(f"   Total principal: ${pool_flows['principal_collected'].sum():,.0f}")
    print(f"   Total defaults: ${pool_flows['default_balance'].sum():,.0f}")
    
    total_balance = loans['funded_amnt'].sum()
    print(f"\n2. Building tranches on total balance ${total_balance:,.0f}...")
    tranches = build_standard_structure(total_balance)
    for name, tr in tranches.items():
        print(f"   {tr.name}: ${tr.initial_balance:,.0f} ({tr.coupon_rate*100:.1f}%)")
    
    print("\n3. Running waterfall...")
    flows = run_waterfall(pool_flows, tranches, servicing_rate=0.01)
    
    print("\n4. Summarising results...")
    summary = compute_tranche_summary(flows, tranches)
    
    return {
        'pool_flows': pool_flows,
        'flows': flows,
        'summary': summary,
        'tranches': tranches,
    }