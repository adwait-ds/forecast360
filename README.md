# Multi-Regressor Time Series Forecaster & What-If Simulator

A Streamlit-based app to build **multi-regressor time series models** and run
**marketing-style what-if simulations**.

Typical use cases (martech POV):

- Forecast **account opens / installs / purchases** using:
  - Media spends (Google, Meta, Affiliate…)
  - Impressions, clicks, sessions, etc.
- See how the forecast changes if you:
  - Increase/decrease spends by channel.
  - Reallocate budget.
- Fix a target (e.g. *“I want 1,000 account opens in next 15 days”*) and find
  how much to scale a specific regressor.

---

## 🔧 Features

1. **CSV upload & configuration**
   - Upload multi-dimensional CSV (GA4 / AppsFlyer / media / CRM).
   - Select:
     - Date column
     - Target metric (to forecast)
     - Numeric regressors (spends, impressions, clicks, etc.)

2. **Automatic EDA**
   - Overall trend chart
   - Month-on-Month (MoM) and Week-on-Week (WoW)
   - Day-of-Week seasonality
   - Trend / seasonality / residual decomposition (additive, period = 7)

3. **Multi-Regressor Forecasting**
   - Aggregates to daily level.
   - Builds time features + lag features.
   - Trains a `RandomForestRegressor` on:
     - Time features
     - Lags (t-1, t-7, rolling 7-day mean)
     - Regressors

4. **Scenario 1 – Change Regressors → See Impact**
   - Adjust each regressor by ±100% (percentage slider).
   - Recompute 15-day (configurable) forecast.
   - Compare:
     - History
     - Baseline forecast
     - Scenario forecast
   - Shows Δ vs baseline.

5. **Scenario 2 – Fix Target → Suggest Regressor Change**
   - Pick **one regressor** to adjust.
   - Specify desired total over the forecast horizon.
   - Binary search for a simple multiplier (e.g. `1.25x` Meta spend).
   - Shows suggested multiplier and the resulting forecast.

---

## 🏗️ Project Structure

```text
multireg_ts_forecaster/
│
├─ app.py                # Main Streamlit app
├─ requirements.txt      # Python dependencies
├─ README.md             # This file
└─ src/
   ├─ __init__.py
   ├─ data_loader.py     # CSV loading, type inference, daily aggregation
   ├─ feature_engineering.py  # Time & lag features, model dataset
   ├─ eda_charts.py      # Trend, MoM/WoW, DOW, decomposition charts
   ├─ modeler.py         # TimeSeriesRegressor (RandomForest-based)
   ├─ scenario_engine.py # Baseline plan, regressor % changes, target solving
   └─ utils.py           # Small helper functions
