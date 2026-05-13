"""
BoZ Policy Rate Platform — shared utilities
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

DATA_PATH = "data/boz_policy_rate_data.csv"
INFLATION_TARGET = 8.0   # BoZ medium-term target


# ─────────────────────────────────────────────
# DATA LOADING & ENGINEERING
# ─────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["Month"] = pd.to_datetime(df["Month"])
    df = df.sort_values("Month").reset_index(drop=True)

    # Fill missing values (forward-fill)
    df = df.ffill()

    # ── Derived features ──────────────────────
    df["Inflation_Gap"] = df["Inflation_Annual"] - INFLATION_TARGET
    df["Policy_Rate_Lag1"] = df["BoZ_Policy_Rate"].shift(1)
    df["Policy_Rate_Lag2"] = df["BoZ_Policy_Rate"].shift(2)
    df["M2_Growth"] = df["Broad_Money_M2"].pct_change(periods=3) * 100   # 3-month rolling
    df["FX_Change"] = df["USDZMW"].pct_change() * 100
    df["FX_Change_3m"] = df["USDZMW"].pct_change(periods=3) * 100
    df["Financial_Conditions_Index"] = (
        df["Average_Lending_Rate"] + df["Weighted_Interbank_Rate"]
    ) / 2
    df["Spread"] = df["Average_Lending_Rate"] - df["Weighted_Interbank_Rate"]

    # Lagged inflation
    df["Inflation_Lag1"] = df["Inflation_Annual"].shift(1)
    df["Inflation_Lag3"] = df["Inflation_Annual"].shift(3)

    df = df.dropna().reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# TAYLOR RULE MODELS
# ─────────────────────────────────────────────
def taylor_standard(df, inflation_target=INFLATION_TARGET, r_star=4.0):
    """Standard Taylor Rule: r = r* + π + 0.5(π-π*) + 0.5(y-y*)"""
    # Use Financial Conditions as output gap proxy
    output_gap_proxy = (df["Actual_Ratio_%"] - df["Actual_Ratio_%"].mean()) / df["Actual_Ratio_%"].std()
    implied = r_star + df["Inflation_Annual"] + 0.5 * df["Inflation_Gap"] + 0.5 * output_gap_proxy
    return implied.values


def taylor_augmented(df, inflation_target=INFLATION_TARGET):
    """Augmented Taylor Rule estimated via OLS: adds FX and financial conditions."""
    X = pd.DataFrame({
        "const": 1.0,
        "inflation_gap": df["Inflation_Gap"],
        "output_gap": (df["Actual_Ratio_%"] - df["Actual_Ratio_%"].mean()),
        "fx_change": df["FX_Change_3m"],
        "fci": df["Financial_Conditions_Index"],
    })
    y = df["BoZ_Policy_Rate"]
    reg = LinearRegression(fit_intercept=False).fit(X, y)
    implied = reg.predict(X)
    coefs = dict(zip(X.columns, reg.coef_))
    return implied, coefs, reg


def taylor_inertial(df):
    """Inertial Taylor Rule: adds lagged policy rate for smoothing."""
    X = pd.DataFrame({
        "const": 1.0,
        "inflation_gap": df["Inflation_Gap"],
        "output_gap": (df["Actual_Ratio_%"] - df["Actual_Ratio_%"].mean()),
        "policy_lag": df["Policy_Rate_Lag1"],
        "fci": df["Financial_Conditions_Index"],
        "fx_change": df["FX_Change_3m"],
    })
    y = df["BoZ_Policy_Rate"]
    reg = LinearRegression(fit_intercept=False).fit(X, y)
    implied = reg.predict(X)
    coefs = dict(zip(X.columns, reg.coef_))
    return implied, coefs, reg


# ─────────────────────────────────────────────
# ML FEATURES
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "Inflation_Annual", "Inflation_Gap", "Inflation_Lag1", "Inflation_Lag3",
    "Broad_Money_M2", "M2_Growth", "USDZMW", "FX_Change", "FX_Change_3m",
    "Lending_Margin", "Average_Lending_Rate", "Weighted_Interbank_Rate",
    "Financial_Conditions_Index", "Spread", "Actual_Ratio_%",
    "Policy_Rate_Lag1", "Policy_Rate_Lag2",
]


def get_features(df):
    cols = [c for c in FEATURE_COLS if c in df.columns]
    return df[cols], df["BoZ_Policy_Rate"]


def train_all_models(df):
    X, y = get_features(df)
    tscv = TimeSeriesSplit(n_splits=5)
    results = {}

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42),
        "XGBoost": xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                                     subsample=0.8, random_state=42, verbosity=0),
    }

    for name, model in models.items():
        rmses, maes = [], []
        for train_idx, test_idx in tscv.split(X):
            Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
            ytr, yte = y.iloc[train_idx], y.iloc[test_idx]
            model.fit(Xtr, ytr)
            preds = model.predict(Xte)
            rmses.append(np.sqrt(mean_squared_error(yte, preds)))
            maes.append(mean_absolute_error(yte, preds))

        # Refit on all data
        model.fit(X, y)
        fitted = model.predict(X)

        # Feature importance
        if hasattr(model, "feature_importances_"):
            importance = dict(zip(X.columns, model.feature_importances_))
        elif hasattr(model, "coef_"):
            importance = dict(zip(X.columns, np.abs(model.coef_)))
        else:
            importance = {}

        results[name] = {
            "model": model,
            "fitted": fitted,
            "rmse": np.mean(rmses),
            "mae": np.mean(maes),
            "importance": importance,
        }

    return results, X, y


# ─────────────────────────────────────────────
# FORECASTING
# ─────────────────────────────────────────────
def forecast_ml(model, df, horizon=6):
    """
    Step-ahead forecasting using the trained model.
    Rolls forward feature rows naively by propagating last known state.
    """
    X, y = get_features(df)
    last_row = X.iloc[-1].copy()
    last_policy_rate = df["BoZ_Policy_Rate"].iloc[-1]
    last_date = df["Month"].iloc[-1]

    forecasts = []
    dates = []
    current_row = last_row.copy()

    for h in range(1, horizon + 1):
        pred = model.predict(current_row.values.reshape(1, -1))[0]
        pred = float(np.clip(pred, 5.0, 25.0))
        forecasts.append(pred)
        next_date = last_date + pd.DateOffset(months=h)
        dates.append(next_date)

        # Update lag features for next step
        if "Policy_Rate_Lag2" in current_row.index:
            current_row["Policy_Rate_Lag2"] = current_row.get("Policy_Rate_Lag1", pred)
        if "Policy_Rate_Lag1" in current_row.index:
            current_row["Policy_Rate_Lag1"] = pred
        if "Inflation_Lag3" in current_row.index:
            current_row["Inflation_Lag3"] = current_row.get("Inflation_Lag1", current_row["Inflation_Annual"])
        if "Inflation_Lag1" in current_row.index:
            current_row["Inflation_Lag1"] = current_row["Inflation_Annual"]

    return pd.DataFrame({"Month": dates, "Forecast": forecasts})


def get_best_model(results):
    return min(results.items(), key=lambda x: x[1]["rmse"])[0]


# ─────────────────────────────────────────────
# POLICY SIGNAL LOGIC
# ─────────────────────────────────────────────
def classify_policy_gap(current_rate, implied_rate):
    gap = current_rate - implied_rate
    if gap > 0.75:
        return "Tight", gap
    elif gap < -0.75:
        return "Accommodative", gap
    else:
        return "Neutral", gap


def generate_policy_direction(current_rate, implied_rate, inflation, inflation_target=INFLATION_TARGET,
                               fx_change=None, m2_growth=None):
    gap = implied_rate - current_rate
    bps = round(abs(gap) / 0.25) * 25   # round to nearest 25bps

    if gap > 0.50:
        direction = "Hike"
        bps_val = min(bps, 150)
        action = f"Hike by {bps_val} bps"
    elif gap < -0.50:
        direction = "Cut"
        bps_val = min(bps, 100)
        action = f"Cut by {bps_val} bps"
    else:
        direction = "Hold"
        action = "Hold"

    inflation_flag = "above" if inflation > inflation_target else "below"
    inflation_text = f"Inflation is {inflation_flag} the {inflation_target}% target at {inflation:.1f}%."

    fx_text = ""
    if fx_change is not None:
        if fx_change > 2:
            fx_text = f"The kwacha has depreciated {fx_change:.1f}% adding imported inflation pressure."
        elif fx_change < -2:
            fx_text = f"The kwacha has appreciated {abs(fx_change):.1f}%, providing some price relief."
        else:
            fx_text = "The exchange rate is relatively stable."

    m2_text = ""
    if m2_growth is not None:
        if m2_growth > 15:
            m2_text = f"Broad money growth of {m2_growth:.1f}% signals elevated liquidity."
        elif m2_growth < 5:
            m2_text = f"Broad money growth of {m2_growth:.1f}% indicates tight liquidity conditions."
        else:
            m2_text = f"Broad money growth of {m2_growth:.1f}% is within manageable bounds."

    justification = " ".join(filter(None, [inflation_text, fx_text, m2_text]))
    return direction, action, justification


def generate_mpc_paragraph(df, current_rate, taylor_implied, ml_forecast, best_model_name,
                             direction, action, policy_stance, inflation_target=INFLATION_TARGET):
    latest = df.iloc[-1]
    inflation = latest["Inflation_Annual"]
    fx = latest["USDZMW"]
    fx_change = latest["FX_Change_3m"]
    m2 = latest["M2_Growth"]

    inf_desc = "above" if inflation > inflation_target else "below"
    fx_desc = "depreciation pressure" if fx_change > 0 else "appreciation trend"
    m2_desc = "elevated" if m2 > 15 else ("subdued" if m2 < 5 else "moderate")
    stance_lower = policy_stance.lower()

    para = (
        f"Current macroeconomic conditions in Zambia reflect a complex policy environment. "
        f"Headline inflation stands at {inflation:.1f}%, which is {inf_desc} the Bank of Zambia's "
        f"medium-term target of {inflation_target:.0f}%. "
        f"The exchange rate is at K{fx:.2f}/USD, with {fx_desc} observed over the near term. "
        f"Broad money growth of {m2:.1f}% indicates {m2_desc} liquidity conditions. "
        f"Taylor Rule analysis places the model-implied policy rate at {taylor_implied:.2f}%, "
        f"while the {best_model_name} model forecasts {ml_forecast:.2f}% over the near-term horizon. "
        f"The current policy rate of {current_rate:.2f}% appears {stance_lower} relative to model estimates. "
        f"On balance, a **{action}** decision is consistent with maintaining price stability "
        f"and supporting the Bank of Zambia's macroeconomic objectives."
    )
    return para
