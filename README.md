# BoZ Policy Rate Forecast & MPC Briefing Platform

A policy-grade Central Bank Policy Rate Forecast and Analysis Platform for the Bank of Zambia.

## Features

| Page | Description |
|------|-------------|
| 📊 Dashboard Overview | Live macro KPIs, policy rate vs model-implied, trend charts |
| 🔮 Forecasting Engine | 3/6/12-month forecasts — Taylor Rule + ML + Blended |
| 📐 Taylor Rule Analysis | Coefficient estimation, policy deviation diagnostics |
| 🎛️ Scenario Analysis | Stress-test with custom inflation/FX/liquidity assumptions |
| 🔬 Model Diagnostics | Feature importance, residuals, model comparison |
| 📋 MPC Brief | Decision-ready executive briefing with export (TXT + CSV) |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your data file
#    Expected: data/boz_policy_rate_data.csv
#    Columns: Month, Inflation_Annual, Broad_Money_M2, USDZMW,
#             Lending_Margin, Average_Lending_Rate,
#             Weighted_Interbank_Rate, Actual_Ratio_%, BoZ_Policy_Rate

# 3. Run the app
streamlit run app.py
```

## Data

- **Source**: Bank of Zambia monthly data
- **Period**: January 2013 – Present
- **Frequency**: Monthly
- **Target**: `BoZ_Policy_Rate`

## Models

| Model | CV RMSE | Notes |
|-------|---------|-------|
| Linear Regression | ~0.44 | Best performing |
| Random Forest | ~1.40 | Non-linear patterns |
| XGBoost | ~1.71 | Gradient boosting |

## Taylor Rule Variants

1. **Standard Taylor Rule** — Classic r* + π + 0.5(π−π*) + 0.5(y gap)
2. **Augmented Taylor Rule** — Adds FX depreciation + financial conditions
3. **Inertial Taylor Rule** — Adds lagged policy rate for smoothing

## Configuration

Edit `utils.py` to change:
- `INFLATION_TARGET` (default: 8.0%)
- Feature columns used for ML

## Inflation Target

Default: **8.0%** (BoZ medium-term target)

## Structure

```
boz_platform/
├── app.py                          # Page 1: Dashboard
├── utils.py                        # Core engine
├── requirements.txt
├── data/
│   └── boz_policy_rate_data.csv
├── pages/
│   ├── 2_Forecasting_Engine.py
│   ├── 3_Taylor_Rule_Analysis.py
│   ├── 4_Scenario_Analysis.py
│   ├── 5_Model_Diagnostics.py
│   └── 6_MPC_Brief.py
└── .streamlit/
    └── config.toml
```
