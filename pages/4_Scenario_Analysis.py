"""
Page 4 — Scenario Analysis
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (load_data, train_all_models, taylor_augmented,
                   forecast_ml, get_best_model, INFLATION_TARGET,
                   classify_policy_gap, generate_policy_direction)

st.set_page_config(page_title="Scenario Analysis", page_icon="🎛️", layout="wide")
st.markdown("""
<style>
.section-header{font-size:1.1rem;font-weight:700;color:#1a3a5c;
    border-bottom:2px solid #1a3a5c;padding-bottom:6px;margin-bottom:16px;}
.scenario-card{background:white;border-radius:8px;padding:16px 20px;
    box-shadow:0 2px 8px rgba(0,0,0,0.1);border-left:5px solid;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def get_data(): return load_data()
@st.cache_data
def get_models():
    df = get_data()
    return train_all_models(df)

df = get_data()
results, X, y = get_models()
aug_implied, aug_coefs, aug_reg = taylor_augmented(df)
best_name = get_best_model(results)
latest = df.iloc[-1]

st.markdown("## 🎛️ Scenario Analysis")
st.markdown("*Adjust macroeconomic parameters and simulate the policy rate path*")
st.markdown("---")

# ── Scenario Inputs ───────────────────────────
st.markdown('<div class="section-header">Scenario Parameters</div>', unsafe_allow_html=True)

SCENARIOS = {
    "Baseline (Current)": {
        "inflation": float(latest["Inflation_Annual"]),
        "usdzmw": float(latest["USDZMW"]),
        "m2_growth": float(latest["M2_Growth"]) if not np.isnan(latest["M2_Growth"]) else 10.0,
        "interbank": float(latest["Weighted_Interbank_Rate"]),
    },
    "Elevated Inflation": {"inflation": latest["Inflation_Annual"] + 3.0, "usdzmw": latest["USDZMW"] + 1.0, "m2_growth": 18.0, "interbank": latest["Weighted_Interbank_Rate"] + 1.5},
    "Severe FX Pressure": {"inflation": latest["Inflation_Annual"] + 1.5, "usdzmw": latest["USDZMW"] + 4.0, "m2_growth": 14.0, "interbank": latest["Weighted_Interbank_Rate"] + 2.0},
    "Disinflation": {"inflation": max(6.0, latest["Inflation_Annual"] - 4.0), "usdzmw": latest["USDZMW"] - 0.5, "m2_growth": 8.0, "interbank": max(7.0, latest["Weighted_Interbank_Rate"] - 2.0)},
    "Custom": None,
}

col_s, col_h = st.columns([1.5, 1])
with col_s:
    preset = st.selectbox("Preset Scenario", list(SCENARIOS.keys()), index=0)

with col_h:
    horizon = st.select_slider("Forecast Horizon (months)", options=[3, 6, 12], value=6)

if SCENARIOS[preset] is not None:
    params = SCENARIOS[preset]
else:
    params = {
        "inflation": float(latest["Inflation_Annual"]),
        "usdzmw": float(latest["USDZMW"]),
        "m2_growth": 10.0,
        "interbank": float(latest["Weighted_Interbank_Rate"]),
    }

st.markdown("<br>", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
with c1: inflation_s = st.slider("Inflation (%)", 4.0, 30.0, params["inflation"], 0.1, format="%.1f%%")
with c2: usdzmw_s = st.slider("USD/ZMW Rate", 5.0, 40.0, params["usdzmw"], 0.1, format="K%.2f")
with c3: m2_s = st.slider("M2 Growth (%)", -5.0, 40.0, params["m2_growth"], 0.5, format="%.1f%%")
with c4: interbank_s = st.slider("Interbank Rate (%)", 5.0, 30.0, params["interbank"], 0.25, format="%.2f%%")

# ── Build scenario df ──────────────────────────
def build_scenario_df(df, inflation, usdzmw, m2_growth, interbank):
    """Create a modified dataframe for scenario forecasting"""
    sc = df.copy()
    sc.loc[sc.index[-1:], "Inflation_Annual"] = inflation
    sc.loc[sc.index[-1:], "USDZMW"] = usdzmw
    sc.loc[sc.index[-1:], "M2_Growth"] = m2_growth
    sc.loc[sc.index[-1:], "Weighted_Interbank_Rate"] = interbank
    sc.loc[sc.index[-1:], "Inflation_Gap"] = inflation - INFLATION_TARGET
    sc.loc[sc.index[-1:], "Financial_Conditions_Index"] = (
        sc.loc[sc.index[-1], "Average_Lending_Rate"] + interbank
    ) / 2
    return sc

sc_df = build_scenario_df(df, inflation_s, usdzmw_s, m2_s, interbank_s)
sc_fc = forecast_ml(results[best_name]["model"], sc_df, horizon=horizon)
bl_fc = forecast_ml(results[best_name]["model"], df, horizon=horizon)

# Taylor Rule scenario
inf_gap_s = inflation_s - INFLATION_TARGET
aug_last = aug_coefs.get("const", 0) + aug_coefs.get("inflation_gap", 0.5) * inf_gap_s
aug_last = float(np.clip(aug_last + df["BoZ_Policy_Rate"].iloc[-1] * 0.3, 8.0, 25.0))
taylor_sc = [aug_last] * horizon

# ── Comparison chart ──────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">Scenario vs Baseline Policy Path</div>', unsafe_allow_html=True)

fig = go.Figure()
# Historical
fig.add_trace(go.Scatter(x=df["Month"], y=df["BoZ_Policy_Rate"],
                          name="Historical", line=dict(color="#1a3a5c", width=2)))
# Baseline forecast
fig.add_trace(go.Scatter(x=bl_fc["Month"], y=bl_fc["Forecast"],
                          name="Baseline Forecast", line=dict(color="#2a9d8f", width=2, dash="dash"),
                          mode="lines+markers", marker=dict(size=6)))
# Scenario forecast
fig.add_trace(go.Scatter(x=sc_fc["Month"], y=sc_fc["Forecast"],
                          name=f"Scenario: {preset}", line=dict(color="#e63946", width=2.5),
                          mode="lines+markers", marker=dict(size=8)))
# Taylor scenario
fig.add_trace(go.Scatter(x=sc_fc["Month"], y=taylor_sc,
                          name="Taylor Rule (Scenario)", line=dict(color="#ff9f1c", width=2, dash="dot"),
                          mode="lines+markers", marker=dict(size=6, symbol="square")))
# Vertical separator
fig.add_vline(x=df["Month"].iloc[-1], line_dash="dash", line_color="#6c757d")
fig.update_layout(height=400, margin=dict(t=10, b=20, l=0, r=0),
                  plot_bgcolor="white", paper_bgcolor="white",
                  legend=dict(orientation="h", y=-0.2),
                  yaxis_title="Policy Rate (%)")
st.plotly_chart(fig, use_container_width=True)

# ── Scenario summary ──────────────────────────
st.markdown('<div class="section-header">Scenario Impact Summary</div>', unsafe_allow_html=True)

current_rate = df["BoZ_Policy_Rate"].iloc[-1]
sc_end = sc_fc["Forecast"].iloc[-1]
bl_end = bl_fc["Forecast"].iloc[-1]
delta = sc_end - bl_end
stance, gap = classify_policy_gap(current_rate, sc_end)
direction, action, justification = generate_policy_direction(
    current_rate, sc_end, inflation_s,
    fx_change=(usdzmw_s - latest["USDZMW"]) / latest["USDZMW"] * 100,
    m2_growth=m2_s
)

color_map = {"Tight": "#dc3545", "Neutral": "#198754", "Accommodative": "#fd7e14"}
border_col = color_map[stance]

cols = st.columns(4)
metrics = [
    ("Current Rate", f"{current_rate:.2f}%"),
    ("Scenario End-Rate ({horizon}m)".replace("{horizon}", str(horizon)), f"{sc_end:.2f}%"),
    ("vs Baseline", f"{delta:+.2f} pp"),
    ("Policy Stance", stance),
]
for col, (label, val) in zip(cols, metrics):
    with col:
        st.metric(label, val)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(f"""
<div class="scenario-card" style="border-left-color:{border_col}">
    <div style="font-size:1.1rem;font-weight:700;color:{border_col};margin-bottom:8px">
        📢 Scenario Signal: {action}
    </div>
    <div style="color:#495057;font-size:0.9rem">{justification}</div>
</div>
""", unsafe_allow_html=True)

# ── Multi-scenario comparison ─────────────────
st.markdown("<br>")
st.markdown('<div class="section-header">Multi-Scenario Rate Comparison ({horizon}-Month Horizon)'.replace("{horizon}", str(horizon)) + '</div>', unsafe_allow_html=True)

sc_rows = []
for sc_name, sc_params in SCENARIOS.items():
    if sc_params is None:
        sc_params = {"inflation": inflation_s, "usdzmw": usdzmw_s, "m2_growth": m2_s, "interbank": interbank_s}
        sc_name = "Custom"
    sc_temp = build_scenario_df(df, sc_params["inflation"], sc_params["usdzmw"], sc_params["m2_growth"], sc_params["interbank"])
    sc_fc_temp = forecast_ml(results[best_name]["model"], sc_temp, horizon=horizon)
    sc_rows.append({
        "Scenario": sc_name,
        "Inflation": f"{sc_params['inflation']:.1f}%",
        "USD/ZMW": f"K{sc_params['usdzmw']:.2f}",
        "M2 Growth": f"{sc_params['m2_growth']:.1f}%",
        f"Implied Rate ({horizon}m)": f"{sc_fc_temp['Forecast'].iloc[-1]:.2f}%",
        "vs Current": f"{sc_fc_temp['Forecast'].iloc[-1] - current_rate:+.2f} pp",
    })

st.dataframe(pd.DataFrame(sc_rows), use_container_width=True, hide_index=True)
