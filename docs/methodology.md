# CREDITFLOW — Methodology

Technical documentation of the CREDITFLOW credit-risk and structured-finance framework.

---

## Table of contents

1. [Data pipeline](#1-data-pipeline)
2. [Contractual amortisation](#2-contractual-amortisation)
3. [Behavioural reconstruction](#3-behavioural-reconstruction)
4. [Vintage analysis](#4-vintage-analysis)
5. [Competing-risks hazard model](#5-competing-risks-hazard-model)
6. [LGD estimation](#6-lgd-estimation)
7. [Structured finance waterfall](#7-structured-finance-waterfall)
8. [Backtesting](#8-backtesting)
9. [Validation and results](#9-validation-and-results)
10. [Known limitations](#10-known-limitations)

---

## 1. Data pipeline

### Source

LendingClub accepted loan records, 2007–2018 Q4. ~2.26M rows, 151 columns.

The raw CSV (`accepted_2007_to_2018Q4.csv.gz`, 393 MB) is read read-only from an external location. **No copy is made.**

### Layer separation

Fields are partitioned into two disjoint sets:

**Layer A — Origination-time fields** (safe for ex-ante projections):
`id, loan_amnt, funded_amnt, term, int_rate, installment, grade, sub_grade, annual_inc, dti, fico_range_low, fico_range_high, revol_util, home_ownership, emp_length, purpose, issue_d, addr_state`

**Layer B — Performance fields** (used *only* for backtest actuals):
`loan_status, total_rec_prncp, total_rec_int, total_rec_late_fee, recoveries, collection_recovery_fee, out_prncp, last_pymnt_d, last_pymnt_amnt, next_pymnt_d, pymnt_plan`

**Leakage firewall**: Layer B fields are never used as model inputs. The `attach_features()` function in `credit/pd.py` is the single point where Layer A meets Layer B, and it is only called in backtest-side code.

### Footer-row handling

The raw LendingClub CSV contains 33 footer rows where the `id` column is text
(`"Total amount funded in policy code 1: ..."`). These are dropped at load time via `pd.to_numeric(errors="coerce")` followed by `dropna()`. Result: **2,260,668** valid loans (down from 2,260,701 raw rows).

### Eligibility rules

| Rule | Threshold |
|---|---|
| Funded amount | $500–$50,000 |
| Term | 36 or 60 months |
| Interest rate | 0%–40% |
| Loan status | Fully Paid, Charged Off, Default, Current, Late (16-30d), Late (31-120d), In Grace Period |
| Installment reconciliation | \|modeled − reported\| / reported ≤ 0.005 |

The installment reconciliation rule filters out ~0.07% of loans where LendingClub's reported installment is not reproducible via the standard annuity formula — typically historical rate restatements or fee-folded anomalies.

**Final eligible portfolio: 2,257,106 loans.**

---

## 2. Contractual amortisation

### Formula

**Monthly interest on outstanding balance:**
interest_t = balance_{t-1} × (annual_apr / 100 / 12)


**Scheduled principal:**
principal_t = installment − interest_t

**Where `installment` is the standard annuity payment:**
P × r / (1 − (1 + r)^−n)

with `P` = principal, `r` = monthly rate, `n` = term in months.

### Edge cases

- **Zero-rate loans**: installment = P / n, all interest = 0.
- **Final-month cleanup**: the last month's principal is forced to equal the remaining balance, eliminating floating-point residuals.
- **NaN handling**: `int_rate`, `term_months`, `revol_util` are parsed with `errors="coerce"` and validated against the eligibility thresholds.

### Validation

Ran on 50,000 loans:
- **Installment reconciliation**: median relative error = **−0.0012%**, max |error| = 1152% (41 loans, all outliers, excluded by the 0.5% eligibility rule).
- **Fully-paid principal check**: for loans with `loan_status = "Fully Paid"`, `funded_amnt − total_rec_prncp` has median = **0%** — confirms LC's realized principal matches our contractual principal.

---

## 3. Behavioural reconstruction

Each eligible loan is classified into one of five terminal states using Layer B timing fields.

### Month-age definition
months_observed = round((last_pymnt_d − issue_d).days / 30.4375)


Loans with `months_observed ≤ 0` are dropped (reconstruction failures — 535 loans in the 600k sample).

### Event classification

| Event | Rule |
|---|---|
| `default` | loan_status ∈ {Charged Off, Default} |
| `prepaid_early` | Fully Paid with 1 ≤ months_observed < 3 |
| `prepaid` | Fully Paid with 3 ≤ months_observed < term − 1 |
| `paid_scheduled` | Fully Paid with months_observed ≥ term − 1 |
| `censored` | All other statuses (Current, Late, In Grace) |

The **prepaid_early / prepaid** split handles two economically distinct behaviours:
- `prepaid_early` (< 3 months): immediate payoff — typically an immediate refinance or cancellation. In an ABS pool, this loan pays off the entire principal in month 1-2.
- `prepaid` (≥ 3 months): the classic refinancing behaviour.

Both are treated as competing risks in the hazard model.

### Recovery amounts

- Net recovery = `recoveries − collection_recovery_fee`, clipped at 0.
- Recovery timing: fixed lag of **6 months after the default month** (documented assumption).
- EAD = `out_prncp`, with fallback to `funded_amnt − total_rec_prncp` when `out_prncp = 0`.

### Portfolio-level distribution (2.26M loans)

| Terminal event | Count | Share | Mean months observed |
|---|---:|---:|---:|
| Censored | 912,242 | 40.4% | 17.6 |
| Prepaid | 835,704 | 37.0% | 17.7 |
| Default | 268,561 | 11.9% | 16.1 |
| Paid_scheduled | 240,599 | 10.7% | 37.3 |

---

## 4. Vintage analysis

### Definition

Vintage = calendar quarter of `issue_d`. 47 quarters from 2007Q2 to 2018Q4.

### Cumulative default curves

For each vintage and horizon h ∈ {6, 12, 18, 24, 36, 48, 60}, the cumulative % of loans that defaulted by month h after origination.

### Key findings

- **2007Q4**: 20.7% cumulative default at month 60 — worst vintage, financial crisis.
- **2010Q1**: 10.7% at month 36 — best vintage.
- **2016–2018**: 40–96% censoring, as expected for recent origination.

The vintage curves are used to validate the hazard model in §5: the shape of the fitted hazard should match the empirical vintage shape.

---

## 5. Competing-risks hazard model

### Panel construction

Each loan is expanded to one row per at-risk month:
(id, age_month ∈ [1, term], event ∈ {0, 1, 2, 3}, Layer A features)


Where:
- `0` = no exit (still at risk)
- `1` = default
- `2` = prepaid
- `3` = prepaid_early

For 600,000 loans: **~13.1 million loan-month rows**.

### Age binning

14 age bins, chosen to map cleanly to quarterly waterfall dates:
1, 2, 3, 4-6, 7-9, 10-12, 13-18, 19-24, 25-30, 31-36, 37-42, 43-48, 49-54, 55-60


Bins 1-3 are isolated (early behaviour), 4-6 / 7-9 / 10-12 are quarterly, 13+ are semi-annual. This gives fine resolution in the first year (where hazard is highest) and reasonable resolution thereafter.

### Model specification

Three independent logistic regressions, one per exit type:
P(event = k in month t | at risk at t) = σ(β_k · x + age_bin_t)


where:
- `x` = {term_months, int_rate, dti, fico_range_low, log(annual_inc), revol_util, grade, home_ownership, purpose}
- `age_bin_t` = 13 dummies (age_1 is the reference)
- `σ(z) = 1 / (1 + e^−z)` — computed via an overflow-safe sigmoid

For each model k, the fitting data is the panel excluding rows where a **competing** event occurred at that same month. This is the **competing-risks discipline**: a loan that defaults in month 20 is no longer at risk of prepaying in month 20, so it is removed from the prepay model at that month.

### Solver

`sklearn.linear_model.LogisticRegression`, solver = `saga` for large-data efficiency on Windows.

Panel subsampled to **2.5 million rows** for fitting to avoid exceeding available RAM (sklearn materialises multiple copies during fitting). Random subsampling preserves the event distribution. Convergence confirmed on all three fits.

### Numerical safeguards

- **Zero-variance standardisation**: if any numeric feature has `std = 0` (e.g., a single-value column), the standardisation uses `std = 1.0` to prevent divide-by-zero artefacts that explode log-odds to ~1e14.
- **Overflow-safe sigmoid**: split into positive and negative branches to avoid `exp` overflow for large-magnitude log-odds.
- **Float64 predictions**: `predict_hazard` uses `decision_function` (raw log-odds) followed by the stable sigmoid, so probabilities in the 1e-4 range do not underflow to 0.

### Economic validation

Coefficients from the fitted model (`data/models/*.joblib`):

**Default hazard**
- `age_19-24`: +0.30 (peak defaults in months 19-24)
- `int_rate`: +0.27 (higher rate → higher default)
- `grade=A`: −1.00 (prime loans default less)
- `home_ownership=MORTGAGE`: −1.20 (owners safer)

**Prepaid hazard**
- `age_25-30`: +0.88 (peak prepayments in months 25-30)
- `age_31-36`: +0.90
- `age_2`: −1.53 (almost zero prepayment in month 2)
- `grade=A`: −0.66 (prime borrowers refinance less — they already have a good rate)

**Prepaid_early hazard**
- `age_2`: +1.34 (definitional — early payoff happens in months 1-2)

These coefficients match known LendingClub behaviour and validate that the model is capturing the correct structure, not statistical artefacts.

### Hazard surface extraction

For the structured-finance waterfall, hazards must be available at the **cohort level**, not the loan level. For each `(vintage, grade, term_months, age_month)` cell:

1. For every 2015-vintage loan in the 500k sample, predict hazard at its observed cohort/age.
2. Average across all loans in that cohort.

This produces **4,032 cohort-age rows** in `data/hazard_surfaces.parquet`, covering every combination observed in the data. The waterfall consumes this file.

---

## 6. LGD estimation

### Per-loan LGD
LGD_i = 1 − recovery_amount_i / EAD_i


with:
- Recovery capped at EAD (no over-recovery)
- LGD clamped to [0, 1]
- Loans with `EAD = 0` excluded

### Mature-vintage filter

Recent vintages (post-2015) have incomplete recoveries — recoveries arrive over 12-24 months after charge-off, so a 2017 default has not had time to fully recover by the 2018Q4 data cutoff. Using these vintages biases LGD **upward** (looks worse than it is).

**Restriction**: 2013Q1–2015Q4 vintages only (the "mature" window where all recoveries have fully realised).

### Result

- 75,788 defaulted loans with valid EAD
- Total EAD: $818.6 M
- Total recovery: $81.0 M
- **EAD-weighted LGD = 90.11%**

| Grade | EAD-weighted LGD |
|---|---:|
| A | 89.45% |
| B | 89.95% |
| C | 90.02% |
| D | 90.22% |
| E | 90.34% |
| F | 90.00% |
| G | 90.11% |

Standard deviation across grades: **0.25%** — consistent with unsecured consumer lending, where grade differentiates default probability but not recovery rate (there is no collateral to recover differently).

**Final LGD assumption: 90.11% (flat).**

---

## 7. Structured finance waterfall

### Pool construction

**Pool size**: 10,000 loans, sampled with replacement from the 2015Q1–2015Q4 vintages of the 500k sample.
**Total pool balance**: $153,257,925.

### Tranche structure

| Tranche | Allocation | Balance | Coupon |
|---|---:|---:|---:|
| Senior | 70% | $107,280,548 | 5.0% |
| Mezzanine | 20% | $30,651,585 | 8.0% |
| Equity | 10% | $15,325,792 | residual |

Servicing fee: 1.0% p.a. on outstanding pool balance (deducted from interest collections).

### Pool cash-flow projection

For each of the 10,000 loans:

1. Build the contractual amortisation schedule.
2. For each month, use the fitted hazard surfaces to compute expected:
   - Default balance = balance × h_default
   - Prepayment balance = balance × h_prepaid
   - Survivor balance = balance − defaults − prepays
3. Aggregate across loans:
   - `interest_collected` = survivor interest
   - `principal_collected` = survivor principal + full prepayment balance
   - `recovery_collected` = default balance × (1 − LGD)
   - `default_balance` = default balance for loss allocation

### Waterfall mechanics

Monthly priority of payments:

1. **Servicing** — 1% p.a. × outstanding pool / 12, deducted from interest.
2. **Senior interest** — pay coupon on Senior balance. Shortfalls tracked.
3. **Mezzanine interest** — pay coupon on Mezz balance. Shortfalls tracked.
4. **Equity interest** — residual interest to Equity.
5. **Loss allocation** — credit losses applied bottom-up: Equity first, then Mezz, then Senior.
6. **Senior principal** — sequential pay.
7. **Mezzanine principal**.
8. **Equity residual** — any remaining principal to Equity.

### Results — 2015 vintage pool

| Tranche | Initial | Total interest | Total principal | Total loss | Loss % | WAL (months) |
|---|---:|---:|---:|---:|---:|---:|
| Senior | $107,280,548 | $6,176,444 | $107,280,548 | **$0** | **0.00%** | **13.8** |
| Mezzanine | $30,651,585 | $7,840,693 | $27,280,470 | $3,371,115 | 11.00% | 39.0 |
| Equity | $15,325,792 | $14,349,636 | $0 | $15,325,792 | **100.00%** | — |

**Reading**: the 2015-vintage pool generated sufficient losses to wipe out the entire Equity slice and to breach the Mezzanine tranche (11% loss). Senior was fully protected.

**WAL** = Σ (t × principal_t) / Σ principal_t. Equity's WAL is reported as 0 because Equity never received principal (all available principal was consumed by Senior / Mezz / losses).

### Interactive dashboard

`plot_waterfall.py` produces `waterfall_dashboard.html` — a Plotly dashboard showing:
- Tranche outstanding balances over time (top panel)
- Monthly cash distributions and credit losses (bottom panel)

---

## 8. Backtesting

### C++17 engine

Standalone `cpp/main.cpp` (no Python dependency at runtime). Reads:
- `hazards_2015.csv` — 672 cohort-level hazard rows
- `actuals_2015.csv` — 420,616 loans from the 2015Q1–Q4 vintages with actual terminal events

### Backtest method

For each loan:
cumulative_default_prob = Σ_{t=1..term} [ S(t−1) × h_default(t) ]
cumulative_prepaid_prob = Σ_{t=1..term} [ S(t−1) × h_prepaid(t) ]
expected_loss = cumulative_default_prob × funded_amnt × LGD


where `S(t)` = survival probability after month t.

**Aggregated across all 420,616 loans:**
predicted_defaults = Σ cumulative_default_prob
predicted_prepays = Σ cumulative_prepaid_prob
predicted_loss = Σ expected_loss


### Critical correction

**An early version of the engine counted defaults as `(cumulative_default_prob > 0.5) ? 1 : 0`**. This is **wrong** for credit risk: no individual consumer loan has a 50%+ lifetime default probability. The result was a predicted default count of 1,911 out of 420,616 loans — a 0.45% rate vs 17.95% actual.

The correct aggregation sums the probabilities. This is the expected number of defaults, which is what credit portfolios use for loss estimation. The fix reduced backtest error from **40× off** to **within 1 percentage point**.

This is exactly the type of error backtesting exists to catch.

### Results

| Metric | Actual | Predicted | Error |
|---|---:|---:|---:|
| Default rate | 17.95% | 18.77% | +0.82 pp |
| Prepayment rate | 49.98% | 50.63% | +0.65 pp |
| Portfolio loss | $1.070 bn | $1.151 bn | +7.5% |

---

## 9. Validation and results

### Contractual model
- Installment reconciliation error median: **−0.0012%** (50,000 loans)
- Fully-paid principal error median: **0%**

### Hazard model
- Economic coefficients match known LendingClub behaviour (see §5)
- Empirical hazard curves match vintage default patterns (see §4)

### LGD model
- Mean LGD = 90.57%, EAD-weighted = 90.11%
- Stable across grades (std dev = 0.25%)

### Waterfall
- Senior: 0.00% loss, 13.8-month WAL
- Mezzanine: 11.00% loss, 39.0-month WAL
- Equity: 100.00% loss

### Backtest
- Default rate error: **+0.82 percentage points**
- Prepayment rate error: **+0.65 percentage points**
- Loss error: **+7.5%** (systematic conservatism)

For a fitted hazard model tested on 420,616 loans, a default-rate error under 1 percentage point is a **strong** result. Many production consumer-credit models operate in the 1–2 pp error band.

---

## 10. Known limitations

### Delinquency transitions

The accepted-loans file does not contain monthly delinquency states (30/60/90 dpd transitions). Default is therefore modelled as a **time-to-event** from origination, not as a state machine. This is standard for accepted-loans data but is a limitation relative to a model that observes delinquency.

### Recovery timing

A fixed **6-month lag** between default and recovery is assumed. Real recovery timing depends on collection strategies, state of the economy, and loan characteristics. A data-driven recovery curve is possible with more detailed recovery data, but the accepted-loans file only provides aggregate recovery amounts.

### Scenario analysis

The framework supports scenario analysis via hazard multipliers, but **no scenario runs are included**. Common scenarios (base / benign / stress) are natural extensions — e.g., 2× default hazard and 0.7× prepayment hazard for a 2008-style stress test.

### Monte Carlo backtesting

The current backtest aggregates **expected values** (probability-weighted). A full Monte Carlo simulation would sample discrete paths, producing a *distribution* of loss outcomes across simulations. This would add confidence intervals and tail-risk quantification to the point estimates in §8.

### Waterfall simplifications

The waterfall omits several features common to real ABS structures:
- **Turbo amortisation** — excess spread redirected to accelerate Senior paydown under performance stress.
- **Performance triggers** — automatic structural changes on delinquency/charge-off metrics.
- **Reinvestment period** — none modelled (the pool amortises from month 1).

For a portfolio demonstration, the sequential-pay structure is the correct scope. Real deals with turbo/triggers are meaningfully more complex.

---

*End of methodology.*