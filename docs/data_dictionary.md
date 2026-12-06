# CREDITFLOW — Data Dictionary

Source: `D:\fabric-credit-risk-lending-club\data\accepted_2007_to_2018Q4.csv.gz`
Rows: ~2.26M | Columns: 151 | Read-only; never modified.

## Layer A — Origination-time fields (safe for ex-ante projections)

| Field | Type | Notes |
|---|---|---|
| id | int | Unique loan identifier |
| loan_amnt | float | Requested amount |
| funded_amnt | float | Amount funded |
| term | str | "36 months" / "60 months" — parse to int |
| int_rate | str | Percent, may include "%" — parse to float |
| installment | float | Monthly scheduled payment |
| grade | str | LC grade A–G |
| sub_grade | str | A1–G5 |
| annual_inc | float | Borrower income |
| dti | float | Debt-to-income (%) |
| fico_range_low | float | FICO lower bound |
| fico_range_high | float | FICO upper bound |
| revol_util | str | Revolving utilisation %, parse |
| home_ownership | str | RENT/OWN/MORTGAGE/OTHER |
| emp_length | str | e.g. "10+ years" — parse to months |
| purpose | str | Loan purpose category |
| issue_d | str | "Mon-YYYY" — origination month |
| addr_state | str | 2-letter state |

## Layer B — Performance fields (backtest actuals ONLY — never model inputs)

| Field | Type | Notes |
|---|---|---|
| loan_status | str | Current/Fully Paid/Charged Off/Late/… |
| total_rec_prncp | float | Cumulative principal received |
| total_rec_int | float | Cumulative interest received |
| total_rec_late_fee | float | Cumulative late fees |
| recoveries | float | Post-chargeoff recoveries |
| collection_recovery_fee | float | Recovery collection cost |
| out_prncp | float | Outstanding principal |
| last_pymnt_d | str | "Mon-YYYY" |
| last_pymnt_amnt | float | Last payment amount |
| next_pymnt_d | str | "Mon-YYYY" |
| pymnt_plan | str | "y"/"n" — payment plan flag |

## Leakage firewall

Layer A → used to build projections (PD, CPR, amortisation).
Layer B → used ONLY to compute realized cash flows in backtests.
Any code that mixes the two in a projection path is a bug.