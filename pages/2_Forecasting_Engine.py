"""
Page 2 — Forecasting Engine
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (load_data, train_all_models, forecast_ml,
                   taylor_augmented, get_best_model, INFLATION_TARGET)

st.set_page_config(page_title="Forecasting Engine", page_icon="🔮", layout="wide")
st.markdown("""
<style>
.section-header{font-size:1.1rem;font-weight:700;color:#1a3a5c;
    border-bottom:2px solid #1a3a5c;padding-bottom:6px;margin-bottom:16px;}
.metric-card{background:white;border-radius:8px;padding:14px 18px;
    box-shadow:0 2px 6px rgba(0,0,0,0.08);border-left:4px solid #1a3a5c;margin-bottom:10px;}
.metric-value{font-size:1.6rem;font-weight:700;color:#1a3a5c;}
.metric-label{font-size:0.78rem;color:#6c757d;text-transform:uppercase;letter-spacing:.05em;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def get_data(): return load_data()
@st.cache_data
def get_models():
    df = get_data()
    return train_all_models(df)

df = get_data()
results, X, y = get_models()
_, aug_implied, _, _, _ = taylor_augmented(df), None, None, None, None

# Recalculate aug
from utils import taylor_augmented as ta
aug_implied, aug_coefs, aug_reg = ta(df)

st.markdown("## 🔮 Forecasting Engine")
st.markdown("*Forecast the BoZ Policy Rate using Taylor Rule and Machine Learning models*")
st.markdown("---")

# ── Controls ──────────────────────────────────
col_ctrl1, col_ctrl2 = st.columns([1, 1])
with col_ctrl1:
    model_choice = st.selectbox("Select Model", list(results.keys()), index=list(results.keys()).index(get_best_model(results)))
with col_ctrl2:
    horizon = st.select_slider("Forecast Horizon (months)", options=[3, 6, 12], value=6)

# ── Forecast ──────────────────────────────────
model_obj = results[model_choice]["model"]
fc_df = forecast_ml(model_obj, df, horizon=horizon)

# Taylor Rule forecast (extrapolate last value with inflation assumption)
taylor_fc_vals = [aug_implied[-1]] * horizon
taylor_fc_dates = fc_df["Month"].values

# Blended
blended_fc = [(t + m) / 2 for t, m in zip(taylor_fc_vals, fc_df["Forecast"])]

# ── Main chart ────────────────────────────────
st.markdown('<div class="section-header">Actual vs Fitted vs Forecast</div>', unsafe_allow_html=True)

fig = go.Figure()

# Historical actual
fig.add_trace(go.Scatter(
    x=df["Month"], y=df["BoZ_Policy_Rate"],
    name="Actual Policy Rate", line=dict(color="#1a3a5c", width=2.5)
))
# Fitted
fig.add_trace(go.Scatter(
    x=df["Month"], y=results[model_choice]["fitted"],
    name=f"{model_choice} (Fitted)", line=dict(color="#2a9d8f", width=1.5, dash="dash")
))
# Taylor Rule fitted
fig.add_trace(go.Scatter(
    x=df["Month"], y=aug_implied,
    name="Augmented Taylor Rule (Fitted)", line=dict(color="#e63946", width=1.5, dash="dot")
))

# Forecast vertical separator
last_date = df["Month"].iloc[-1]
fig.add_vline(x=last_date, line_dash="dash", line_color="#6c757d", line_width=1.5)
fig.add_annotation(x=last_date, y=df["BoZ_Policy_Rate"].max(), text=" Forecast →",
                    showarrow=False, xanchor="left", font=dict(color="#6c757d", size=11))

# ML Forecast
fig.add_trace(go.Scatter(
    x=fc_df["Month"], y=fc_df["Forecast"],
    name=f"{model_choice} Forecast", line=dict(color="#2a9d8f", width=2.5),
    mode="lines+markers", marker=dict(size=7)
))
# Taylor Forecast
fig.add_trace(go.Scatter(
    x=taylor_fc_dates, y=taylor_fc_vals,
    name="Taylor Rule Forecast", line=dict(color="#e63946", width=2, dash="dot"),
    mode="lines+markers", marker=dict(size=6, symbol="square")
))
# Blended Forecast
fig.add_trace(go.Scatter(
    x=fc_df["Month"], y=blended_fc,
    name="Blended Forecast", line=dict(color="#ff9f1c", width=2, dash="longdash"),
    mode="lines+markers", marker=dict(size=6, symbol="diamond")
))

# Confidence band (±0.5 * RMSE)
rmse = results[model_choice]["rmse"]
fig.add_trace(go.Scatter(
    x=list(fc_df["Month"]) + list(reversed(list(fc_df["Month"]))),
    y=list(fc_df["Forecast"] + rmse) + list(reversed(list(fc_df["Forecast"] - rmse))),
    fill="toself", fillcolor="rgba(42,157,143,0.1)",
    line=dict(color="rgba(42,157,143,0)"),
    name="±1 RMSE Band", showlegend=True
))

fig.update_layout(
    height=460, margin=dict(t=10, b=20, l=0, r=0),
    plot_bgcolor="white", paper_bgcolor="white",
    legend=dict(orientation="h", y=-0.22),
    yaxis_title="Policy Rate (%)", xaxis_title=""
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Forecast table & metrics ──────────────────
col_t, col_m = st.columns([1.5, 1])

with col_t:
    st.markdown('<div class="section-header">Forecast Table</div>', unsafe_allow_html=True)
    display = fc_df.copy()
    display["Taylor Rule"] = [f"{v:.2f}%" for v in taylor_fc_vals]
    display["ML Forecast"] = display["Forecast"].map(lambda x: f"{x:.2f}%")
    display["Blended"] = [f"{v:.2f}%" for v in blended_fc]
    display["Month"] = display["Month"].dt.strftime("%b %Y")
    display = display[["Month", "Taylor Rule", "ML Forecast", "Blended"]]
    st.dataframe(display, use_container_width=True, hide_index=True)

with col_m:
    st.markdown('<div class="section-header">Model Performance (CV)</div>', unsafe_allow_html=True)
    for nm, res in results.items():
        best_marker = " ⭐" if nm == get_best_model(results) else ""
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{nm}{best_marker}</div>
            <div style="display:flex;gap:24px;margin-top:4px">
                <div><span style="font-size:1rem;font-weight:700;color:#1a3a5c">{res['rmse']:.3f}</span>
                     <span style="font-size:0.75rem;color:#6c757d"> RMSE</span></div>
                <div><span style="font-size:1rem;font-weight:700;color:#2a9d8f">{res['mae']:.3f}</span>
                     <span style="font-size:0.75rem;color:#6c757d"> MAE</span></div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    current = df["BoZ_Policy_Rate"].iloc[-1]
    end_ml = fc_df["Forecast"].iloc[-1]
    end_blended = blended_fc[-1]
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">End-Horizon ML Forecast ({horizon}m)</div>
        <div class="metric-value">{end_ml:.2f}%</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">End-Horizon Blended ({horizon}m)</div>
        <div class="metric-value">{end_blended:.2f}%</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Projected Change</div>
        <div class="metric-value" style="color:{'#dc3545' if end_blended>current else '#198754'}">
            {end_blended - current:+.2f}%
        </div>
    </div>""", unsafe_allow_html=True)

# ── Download ──────────────────────────────────
st.markdown("---")
csv_out = fc_df.copy()
csv_out["Taylor_Rule_Forecast"] = taylor_fc_vals
csv_out["Blended_Forecast"] = blended_fc
csv_out["Month"] = csv_out["Month"].dt.strftime("%Y-%m")
csv_out = csv_out.rename(columns={"Forecast": f"{model_choice}_Forecast"})
st.download_button("📥 Download Forecast CSV", csv_out.to_csv(index=False),
                   file_name="boz_forecast.csv", mime="text/csv")
