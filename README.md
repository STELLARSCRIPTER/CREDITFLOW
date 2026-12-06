# CREDITFLOW

### Loan Portfolio Cash Flow, Structured Finance & Backtesting Framework

**Quantitative Finance · Credit Risk Modelling · Structured Finance · Financial Engineering · Model Validation**

---

## 1. Overview

**CREDITFLOW** is an independent quantitative finance and structured credit modelling framework built using historical LendingClub loan-level data.

The project reconstructs historical loan behaviour, develops competing-risks hazard models, projects contractual and behavioural cash flows, and evaluates the performance of a simulated structured finance investment.

It brings together credit risk modelling and structured finance mechanics within a unified analytical framework.

The framework models:

- Contractual borrower repayments and amortisation schedules.
- Loan defaults, prepayments, and early prepayments.
- Loss Given Default (LGD) and recovery assumptions.
- Portfolio-level cash flow projections.
- Multi-tranche securitisation and payment waterfalls.
- Senior, Mezzanine, and Equity tranche performance.
- Historical backtesting using a standalone C++17 engine.
- Monte Carlo simulation of portfolio-level credit losses.

The project uses the same underlying LendingClub dataset as an existing credit-risk project, but has a **separate research objective, methodology, implementation, and repository**.

The primary objective is to move beyond borrower-level credit risk prediction and understand how loan-level credit behaviour translates into portfolio cash flows, tranche-level losses, and structured finance investment performance.

---

## 2. Project Highlights

| Component | Implementation and Results |
|---|---|
| Data Engineering | Reconstructed 2.26M loans into a ground-truth behavioural dataset |
| Contractual Cash Flows | Amortisation engine reconciled against LendingClub instalments with 0.0012% median error |
| Credit Risk Modelling | Three logistic competing-risks hazard models |
| Default Prediction | Loan-level monthly default hazard estimation |
| Prepayment Modelling | Separate regular and early prepayment hazard models |
| Loss Given Default | 90.11% EAD-weighted LGD using mature 2013–2015 vintages |
| Structured Finance | Senior / Mezzanine / Equity securitisation waterfall |
| Capital Structure | 70% Senior / 20% Mezzanine / 10% Equity |
| Backtesting | Independent C++17 historical replay engine |
| Monte Carlo Simulation | 1,000 stochastic simulations across 420,616 loans |
| Visualisation | Interactive Plotly waterfall dashboard |
| Model Validation | Default-rate error of +0.82 percentage points |
| Prepayment Validation | Prepayment-rate error of +0.65 percentage points |
| Test Population | 420,616 loans from 2015Q1–2015Q4 |

---

## 3. Data and Portfolio Construction

### Dataset

**Source:** LendingClub Accepted Loan Records

- Historical period: 2007–2018 Q4
- Approximately 2.26 million loan records
- 151 original columns
- Loan-level origination and performance information

The original LendingClub dataset is treated as read-only.

CREDITFLOW independently reconstructs its required datasets from the raw CSV rather than relying on the Silver Parquet layer from the existing credit-risk project. This is necessary because that layer does not retain all the performance information required for cash-flow backtesting.

### 3.1 Eligibility Criteria

The portfolio construction pipeline applies the following filters:

| Parameter | Eligibility Rule |
|---|---|
| Funded Amount | $500–$50,000 |
| Loan Term | 36 or 60 months |
| Interest Rate | 0–40% |
| Loan Status | Fully Paid, Charged Off, Default, Current, Late, In Grace |
| Instalment Reconciliation | Error ≤ 0.5% |

**Final eligible population: 2,257,106 loans**

Approximately 0.13% of the original records are excluded.

### 3.2 Loan Behaviour Reconstruction

Each loan is assigned a terminal event based on its observed performance history.

| Terminal Event | Definition |
|---|---|
| `default` | Charged Off or Default |
| `prepaid` | Fully Paid with age ≥ 3 months and age < term − 1 |
| `prepaid_early` | Fully Paid with 1 ≤ age < 3 months |
| `paid_scheduled` | Fully Paid with age ≥ term − 1 |
| `censored` | Still performing at the dataset cutoff |

This reconstruction establishes the historical ground truth used for model fitting, cash-flow projections, and validation.

**Recovery assumption:** Recoveries are assumed to arrive six months after default. This is a fixed-lag modelling assumption, with sensitivity analysis identified as future work.

---

## 4. Contractual Cash Flow Modelling

CREDITFLOW includes an amortisation engine to reconstruct contractual loan payment schedules.

The engine models the scheduled principal and interest components of each loan using its original:

- Funded amount
- Contractual interest rate
- Loan term
- Monthly instalment

The reconstructed contractual instalments are reconciled against LendingClub's reported instalment amounts.

**Validation result:** Median reconciliation error of approximately 0.0012%.

This provides the contractual cash flow baseline against which realised borrower behaviour can be evaluated.

The framework subsequently incorporates defaults, prepayments, and recoveries to transform contractual cash flows into behavioural portfolio cash flows.

---

## 5. Credit Risk Modelling

### 5.1 Competing-Risks Hazard Framework

Instead of estimating a single cumulative probability of default, CREDITFLOW uses a competing-risks framework to model the probability of different loan termination events.

Three independent logistic regression models estimate monthly event hazards:

1. Default hazard
2. Regular prepayment hazard
3. Early prepayment hazard

Loans are expanded into an at-risk loan-month panel containing 14 age buckets.

| Age Bucket | Loan Age |
|---|---|
| 1 | Month 1 |
| 2 | Month 2 |
| 3 | Month 3 |
| 4 | Months 4–6 |
| 5 | Months 7–9 |
| 6 | Months 10–12 |
| 7 | Months 13–18 |
| 8 | Months 19–24 |
| 9 | Months 25–30 |
| 10 | Months 31–36 |
| 11 | Months 37–42 |
| 12 | Months 43–48 |
| 13 | Months 49–54 |
| 14 | Months 55–60 |

For a sample of 600,000 loans, the resulting panel contains approximately **13.1 million loan-month observations**.

A stratified 2.5 million-row sample is used for model fitting to maintain computational and memory efficiency.

### 5.2 Hazard Model Specifications

Three separate logistic regression models are fitted on historical loan behaviour.

| Model | Target Event |
|---|---|
| `h_default` | Default during month t, conditional on remaining at risk |
| `h_prepaid` | Regular prepayment during month t |
| `h_prepaid_early` | Early prepayment during month t |

**Model features:**

- Loan grade
- Loan term
- Interest rate
- Debt-to-income ratio (DTI)
- FICO score
- Log annual income
- Revolving credit utilisation
- Home ownership
- Loan purpose
- Loan age bucket

The models follow competing-risks discipline: loans experiencing another terminal event are removed from the relevant risk set at their exit month.

This ensures that estimated hazards represent the probability of an event occurring conditional on the loan remaining at risk.

### 5.3 Economic Sanity Checks

The fitted coefficients exhibit economically interpretable patterns.

**Default Hazard**

- Default hazard peaks during months 19–24.
- The `age_19-24` coefficient is +0.30.
- Higher interest rates are associated with increased default risk (+0.27).
- Grade A loans exhibit substantially lower default hazard (−1.00).
- Mortgage-owning borrowers exhibit lower estimated default hazard (−1.20).

**Regular Prepayment Hazard**

- Prepayment activity increases during months 25–36.
- `age_25-30` coefficient: +0.88.
- `age_31-36` coefficient: +0.90.
- Prepayment hazard is close to zero during the first two months.

**Early Prepayment Hazard**

- Early prepayments are concentrated in the initial loan period.
- Month 2 coefficient: +1.34.
- This behaviour is consistent with the project's early-prepayment classification window.

These patterns provide an economic interpretability check alongside the statistical model outputs.

---

## 6. Loss Given Default (LGD)

CREDITFLOW estimates Loss Given Default using realised default and recovery information.

The loan-level LGD calculation is:

\[
LGD_i = \frac{EAD_i - NetRecovery_i}{EAD_i}
\]

Where:

- **EAD:** Exposure at Default
- **Net Recovery:** Recovery amount after accounting for the modelled recovery assumptions

### 6.1 Mature Vintage Analysis

The LGD estimation uses mature loan vintages from 2013Q1 to 2015Q4.

| Metric | Result |
|---|---:|
| Mature Vintage Period | 2013Q1–2015Q4 |
| Defaulted Loans | 75,788 |
| Mean LGD | 90.57% |
| EAD-Weighted LGD | **90.11%** |

The EAD-weighted LGD of **90.11%** is used as the portfolio loss assumption in the structured finance framework.

LGD remains relatively flat across credit grades, ranging approximately from 89.5% to 90.3%.

This is consistent with the relatively limited recovery protection assumed for unsecured consumer credit.

---

## 7. Structured Finance and Securitisation

One of CREDITFLOW's central components is a multi-tranche securitisation framework.

It transforms loan-level behavioural cash flows into structured investment cash flows through a priority-of-payments waterfall.

### 7.1 Portfolio Construction

A simulated pool of 10,000 loans is selected with replacement from the 2015Q1–2015Q4 vintages.

| Portfolio Parameter | Value |
|---|---:|
| Loan Population | 10,000 |
| Vintage Selection | 2015Q1–2015Q4 |
| Initial Pool Balance | Approximately $153.3M |

The pool is used to evaluate how loan-level defaults, prepayments, and recoveries affect different investor classes.

### 7.2 Capital Structure

The portfolio is divided into three investment tranches.

| Tranche | Allocation | Annual Coupon | Payment Priority |
|---|---:|---:|---|
| Senior | 70% | 5.0% | First |
| Mezzanine | 20% | 8.0% | Second |
| Equity | 10% | Residual | Last |

Additional assumption:

- Servicing fee: 1.0% annually on outstanding pool balance.

The capital structure creates a subordination hierarchy in which Equity absorbs losses first, followed by Mezzanine, with Senior protected by the subordinated capital beneath it.

### 7.3 Waterfall Mechanics

The waterfall distributes monthly portfolio collections according to a defined payment hierarchy.

**Monthly priority of payments:**

1. Deduct servicing fees from interest collections.
2. Pay Senior tranche interest.
3. Pay Mezzanine tranche interest.
4. Allocate credit losses to Equity first.
5. Allocate remaining losses to Mezzanine.
6. Allocate any remaining losses to Senior.
7. Pay Senior principal through sequential amortisation.
8. Pay Mezzanine principal.
9. Distribute residual cash flows to Equity.

The waterfall tracks:

- Outstanding tranche balances
- Interest distributions
- Principal repayments
- Credit loss allocations
- Interest shortfalls
- Weighted Average Life (WAL)

### 7.4 Securitisation Results

**2015 Vintage Portfolio**

| Tranche | Initial Balance | Total Interest | Total Principal | Total Loss | Loss % | WAL |
|---|---:|---:|---:|---:|---:|---:|
| Senior | $107.28M | $6.18M | $107.28M | $0 | 0.00% | 13.8 months |
| Mezzanine | $30.65M | $7.84M | $27.28M | $3.37M | 11.00% | 39.0 months |
| Equity | $15.33M | $14.35M | $0 | $15.33M | 100.00% | — |

### Interpretation

The simulated securitisation produces a clear differentiation in tranche-level risk.

**Senior Tranche**

The Senior tranche absorbs no principal losses and achieves a 13.8-month WAL.

Its seniority and subordination protection shield it from the realised portfolio losses in this simulation.

**Mezzanine Tranche**

The Mezzanine tranche absorbs approximately $3.37 million in losses, representing an 11% loss relative to its original balance.

**Equity Tranche**

The Equity tranche absorbs the entire initial equity balance in credit losses and is completely wiped out.

The result illustrates the importance of first-loss protection and subordination in structured credit.

Under the modelled 2015-vintage portfolio assumptions, the 10% Equity cushion is insufficient to absorb the portfolio's credit losses, while the Senior tranche remains protected.

---

## 8. Historical Backtesting — C++17

CREDITFLOW includes an independent C++17 backtesting engine located in:

- `cpp/main.cpp`
- `cpp/main_mc.cpp`

The engines replay historical loan cohorts using the fitted hazard surfaces and compare modelled outcomes against realised historical performance. This provides an additional validation layer outside the Python modelling pipeline.

### 8.1 Backtesting Methodology

To ensure a rigorous comparison, the backtest uses a **fixed-horizon cohort methodology** (following rating-agency validation practice) across two horizons: **24 months and 36 months**.

**Cohort Definition:**

For horizon `H`, the cohort includes all loans whose fate within `H` months is fully observed. This eliminates survivorship bias (e.g., a loan that defaults at month 12 is correctly included and counted as a 24-month default).

**Cumulative Default Probability:**

```math
PDi = \sum_{t=1}^{H} S_i(t-1)h_{default,i}(t)
```

**Cumulative Prepayment Probability:**

```math
PP_i = \sum_{t=1}^{H} S_i(t-1)\left(h_{prepaid,i}(t)+h_{prepaid\_early,i}(t)\right)
```

Where:

- `S_i(t-1)` represents survival probability up to the previous month.
- `h_default,i(t)` represents the monthly default hazard.
- `h_prepaid,i(t)` and `h_prepaid_early,i(t)` represent the regular and early prepayment hazards.

**Exposure at Default (EAD):**

Losses are calculated using the **scheduled outstanding balance** at the month of default, rather than the original funded amount. This corrects a known overstatement in the initial model, as borrowers amortize principal before defaulting.

The expected-value engine (`main.cpp`) aggregates probability-weighted outcomes across **420,615 loans** in the 2015Q1–2015Q4 test population. The Monte Carlo engine (`main_mc.cpp`) runs **1,000 stochastic paths** to generate a loss distribution.

### 8.2 Backtesting Results (24-Month Horizon)

| **Metric** | **Actual** | **Predicted** | **Error** |
| :--- | :--- | :--- | :--- |
| Cohort Size | 420,615 | 420,615 | — |
| Default Rate | 13.32% | 13.13% | **−0.20 pp** |
| Prepayment Rate | 31.34% | 32.54% | +1.20 pp |
| Portfolio Loss | $602.8M | $606.1M | **+0.55%** |

### 8.3 Backtesting Results (36-Month Horizon)

| **Metric** | **Actual** | **Predicted** | **Error** |
| :--- | :--- | :--- | :--- |
| Cohort Size | 420,562 | 420,562 | — |
| Default Rate | 17.38% | 17.18% | **−0.20 pp** |
| Prepayment Rate | 47.72% | 49.12% | +1.40 pp |
| Portfolio Loss | $716.3M | $710.4M | **−0.83%** |

### 8.4 Monte Carlo Distribution (24-Month Horizon)

| **Metric** | **Actual** | **MC Mean** | **MC P5** | **MC P50** | **MC P95** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Default Rate | 13.32% | 13.12% | 13.04% | 13.12% | 13.21% |
| Portfolio Loss | $602.8M | $620.6M | $615.9M | $620.7M | $625.3M |

The Monte Carlo mean matches the expected-value engine (13.12% vs 13.13%), validating that the stochastic sampling is correctly implemented. The P5–P95 spread on loss is only **$9.4M on $620M** (~1.5% of loss), demonstrating that diversification across 420,000 loans removes almost all idiosyncratic risk.

### 8.5 Model Validation Interpretation

The backtesting results demonstrate **exceptionally close alignment** between predicted and realised portfolio behaviour.

**Default Prediction**

The model underestimates the realised default rate by just **0.20 percentage points** at both the 24-month and 36-month horizons. For an out-of-sample validation on 420,000 loans, this is well inside typical industry tolerance (1–2 pp for consumer credit models).

**Prepayment Prediction**

The predicted prepayment rate differs from realised performance by **1.20 to 1.40 percentage points**, indicating a slight conservatism in prepayment estimation.

**Portfolio Loss Prediction**

The predicted portfolio loss differs from realised losses by less than **1%** at both horizons, confirming that the EAD (outstanding balance) correction successfully calibrated the loss magnitude.

## 9. Monte Carlo Portfolio Simulation

CREDITFLOW extends its expected-value backtesting framework with a **Monte Carlo simulation engine implemented in C++17**.

Rather than relying exclusively on probability-weighted expected outcomes, the simulation generates individual loan-level event paths through the fitted hazard surfaces.

The engine samples each loan's fate month by month, allowing portfolio outcomes to vary across simulation paths.

This produces a distribution of portfolio losses rather than a single deterministic estimate.

### 9.1 Simulation Configuration

| Parameter | Value |
|---|---:|
| Simulation Paths | 1,000 |
| Test Population | 420,616 loans |
| Historical Vintage | 2015Q1–2015Q4 |
| Simulation Method | Discrete loan-level event sampling |
| Engine | C++17 |

### 9.2 Monte Carlo Results

| Metric | Actual | MC Mean | MC P5 | MC P50 | MC P95 |
|---|---:|---:|---:|---:|---:|
| Default Rate | 17.95% | 18.77% | 18.68% | 18.77% | 18.87% |
| Portfolio Loss | $1.070B | $1.151B | $1.144B | $1.151B | $1.157B |

### 9.3 Simulation Interpretation

The P5–P95 portfolio loss spread is approximately **$13 million on a $1.15 billion expected loss**, representing approximately 1.1% of the expected loss.

This relatively narrow distribution illustrates the diversification effect across a large portfolio of approximately 420,000 loans.

The results indicate that aggregate portfolio loss variability arising from individual loan-level event sampling is relatively small compared with the difference between modelled and realised historical losses.

The dominant uncertainty in this backtest is therefore **model error rather than process noise**.

### 9.4 Key Findings

- The model systematically overpredicts defaults by approximately 0.82 percentage points.
- The Monte Carlo mean default rate is 18.77%, compared with the realised 17.95%.
- Expected portfolio loss is approximately 7.5% higher than realised portfolio loss.
- The P5–P95 loss range remains relatively narrow across 1,000 simulation paths.

The simulation demonstrates how individual loan-level uncertainty can be aggregated into a portfolio-level loss distribution.

**Monte Carlo Distribution**

![Monte Carlo Distributions](docs/mc_distribution.png)

---

## 10. Technology Stack

| Technology | Application |
|---|---|
| Python | Data processing, modelling, and orchestration |
| Pandas / NumPy | Data engineering and numerical computation |
| Scikit-learn | Logistic regression hazard models |
| PyArrow / Parquet | Efficient analytical data storage |
| Joblib | Model persistence |
| C++17 | Independent backtesting and Monte Carlo simulation |
| Plotly | Interactive waterfall visualisation |
| Pytest | Unit and regression testing |
| YAML | Portfolio configuration |

---

## 11. Repository Structure

```text
CREDITFLOW/
│
├── configs/
│   └── portfolio.yaml
│
├── data/                         # Gitignored — regenerate from raw
│   ├── actuals.parquet
│   ├── hazard_surfaces.parquet
│   ├── lgd_mature_surface.parquet
│   ├── pool_flows.csv
│   ├── senior_flows.csv
│   ├── mezz_flows.csv
│   ├── equity_flows.csv
│   └── models/
│       ├── default.joblib
│       ├── prepaid.joblib
│       └── prepaid_early.joblib
│
├── src/
│   └── creditflow/
│       ├── data/
│       │   └── loader.py
│       │
│       ├── cashflow/
│       │   ├── contractual.py
│       │   └── behavioral.py
│       │
│       ├── portfolio/
│       │   └── vintages.py
│       │
│       ├── credit/
│       │   ├── pd.py
│       │   └── lgd.py
│       │
│       └── securitization/
│           ├── tranche.py
│           ├── waterfall.py
│           └── structure.py
│
├── cpp/
│   └── main.cpp
│
├── scripts/
│   ├── fit_real_data.py
│   ├── extract_surfaces.py
│   ├── extract_lgd_mature.py
│   ├── run_securitization.py
│   ├── plot_waterfall.py
│   └── export_for_cpp.py
│
├── tests/
│
├── docs/
│   ├── methodology.md
│   └── mc_distribution.png
│
├── README.md
├── requirements.txt
└── pytest.ini
```

---

## 12. Installation and Execution

### Prerequisites

- Python 3.10+
- C++17-compatible compiler
- Git
- LendingClub raw accepted-loan dataset

### 12.1 Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd CREDITFLOW
```

### 12.2 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 12.3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 12.4 Execute the Modelling Pipeline

Run the scripts in the following order.

**Step 1 — Fit Hazard Models**

```bash
python scripts/fit_real_data.py
```

Fits the three logistic regression hazard models using historical loan behaviour.

**Step 2 — Extract Hazard Surfaces**

```bash
python scripts/extract_surfaces.py
```

Generates cohort-level hazard surfaces for default and prepayment modelling.

**Step 3 — Calculate LGD**

```bash
python scripts/extract_lgd_mature.py
```

Computes mature-vintage LGD estimates.

**Step 4 — Execute the Securitisation**

```bash
python scripts/run_securitization.py
```

Constructs the loan pool, projects cash flows, and executes the multi-tranche waterfall.

**Step 5 — Generate the Interactive Dashboard**

```bash
python scripts/plot_waterfall.py
```

Generates the interactive Plotly waterfall dashboard.

Open the resulting `waterfall_dashboard.html` file in a browser.

**Step 6 — Export Data for C++ Backtesting**

```bash
python scripts/export_for_cpp.py
```

**Step 7 — Compile the C++17 Engine**

```bash
cd cpp
g++ -O3 -std=c++17 main.cpp -o backtest.exe
```

**Step 8 — Execute the Backtesting Engine**

```bash
./backtest.exe
```

On Windows, the executable can also be launched using:

```bash
backtest.exe
```

The C++ engine performs the historical replay and Monte Carlo simulation using the exported model inputs.

---

## 13. Testing and Validation

CREDITFLOW includes a dedicated test suite covering its core modelling and financial calculation components.

Run the tests using:

```bash
pytest -v
```

The project contains 30+ unit tests covering key components such as:

- Contractual amortisation calculations
- Loan behaviour reconstruction
- Credit hazard modelling
- LGD calculations
- Tranche balance management
- Waterfall payment mechanics
- Portfolio cash flow calculations

The framework also includes historical reconciliation and out-of-sample backtesting to evaluate the consistency of model outputs.

---

## 14. Key Takeaways

CREDITFLOW demonstrates how loan-level credit risk modelling can be extended into portfolio cash flow analysis and structured finance investment evaluation.

The principal findings are:

**1. Competing-Risks Credit Modelling**

Developed three logistic hazard models to independently estimate default, regular prepayment, and early prepayment behaviour using real LendingClub loan data.

**2. Empirical LGD Estimation**

Estimated an EAD-weighted LGD of 90.11% using mature historical loan vintages.

**3. Contractual and Behavioural Cash Flows**

Reconstructed contractual amortisation schedules and incorporated realised borrower behaviour to generate portfolio-level cash flows.

**4. Structured Finance Waterfall**

Implemented a three-tranche securitisation structure demonstrating the impact of subordination, sequential principal repayment, and first-loss protection.

**5. Independent Model Backtesting**

Built a C++17 replay engine achieving:

- +0.82 percentage-point default-rate error.
- +0.65 percentage-point prepayment-rate error.
- +7.5% portfolio loss overestimation.

**6. Monte Carlo Simulation**

Implemented 1,000 stochastic simulation paths across 420,616 loans to generate portfolio-level default and loss distributions.

**7. End-to-End Quantitative Finance Engineering**

Integrated data engineering, statistical modelling, financial calculations, structured credit mechanics, software testing, and independent backtesting into one reproducible framework.

---

## 15. Limitations and Future Development

Although CREDITFLOW implements a complete loan-to-securitisation modelling workflow, several areas remain open for further research.

| Area | Current Limitation | Potential Extension |
|---|---|---|
| Recovery Modelling | Fixed six-month recovery lag | Empirical recovery timing curves |
| Delinquency Modelling | No intermediate delinquency transitions | Multi-state credit transition framework |
| Scenario Analysis | No completed scenario runs | Macroeconomic and credit stress scenarios |
| Monte Carlo Simulation | Current implementation uses 1,000 paths | Larger simulation sets and convergence analysis |
| Waterfall Triggers | Simplified sequential-pay structure | Performance triggers and turbo amortisation |
| LGD Modelling | Aggregate mature-vintage assumptions | Loan-level or segment-specific LGD models |

### Planned Extensions

**1. Dynamic Recovery Modelling**

Replace the fixed recovery lag with empirically estimated recovery timing distributions.

**2. Multi-State Credit Risk Modelling**

Introduce delinquency states and transition probabilities to represent the progression from performing loans to delinquency and eventual default.

**3. Macroeconomic Stress Testing**

Apply scenario-dependent hazard multipliers to investigate the sensitivity of portfolio performance to deteriorating economic conditions.

**4. Advanced Monte Carlo Analysis**

Increase the number of simulation paths and conduct convergence analysis to evaluate the stability of estimated portfolio loss distributions.

**5. Advanced Securitisation Mechanics**

Implement performance triggers, turbo amortisation, and additional waterfall structures to evaluate more sophisticated structured credit arrangements.

---

## 16. Disclaimer

CREDITFLOW is an independent educational and quantitative research project developed for demonstrating credit risk modelling, cash flow analysis, structured finance mechanics, and model validation.

The portfolio, hazard estimates, securitisation results, and backtesting outputs are based on historical LendingClub data and stated modelling assumptions.

The results do not represent actual investment performance, an issued securitisation, or investment recommendations.

---

## Project Summary

**CREDITFLOW | Loan Portfolio Cash Flow, Structured Finance & Backtesting Framework**

An end-to-end quantitative modelling framework connecting historical consumer credit performance with contractual cash flows, competing-risks hazard estimation, LGD modelling, multi-tranche securitisation, Monte Carlo simulation, and independent C++17 backtesting.

**From individual loan behaviour to structured credit investment performance.**