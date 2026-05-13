"""
BoZ Policy Rate Forecast & MPC Briefing Platform
Main entry point — Dashboard Overview
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from utils import (
    load_data, taylor_standard, taylor_augmented, taylor_inertial,
    train_all_models, INFLATION_TARGET, get_best_model
)

st.set_page_config(
    page_title="BoZ Policy Rate Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background-color: #f8f9fa; }
.metric-card {
    background: white;
    border-radius: 8px;
    padding: 18px 22px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.08);
    border-left: 4px solid #1a3a5c;
}
.metric-value { font-size: 2rem; font-weight: 700; color: #1a3a5c; }
.metric-label { font-size: 0.82rem; color: #6c757d; text-transform: uppercase; letter-spacing: 0.05em; }
.metric-delta { font-size: 0.9rem; font-weight: 600; }
.section-header {
    font-size: 1.1rem; font-weight: 700; color: #1a3a5c;
    border-bottom: 2px solid #1a3a5c; padding-bottom: 6px; margin-bottom: 16px;
}
.sidebar-logo { font-size: 1.4rem; font-weight: 800; color: #1a3a5c; }
.tag-tight    { background:#dc3545; color:white; padding:3px 10px; border-radius:12px; font-size:0.82rem; }
.tag-neutral  { background:#198754; color:white; padding:3px 10px; border-radius:12px; font-size:0.82rem; }
.tag-accomm   { background:#fd7e14; color:white; padding:3px 10px; border-radius:12px; font-size:0.82rem; }
</style>
""", unsafe_allow_html=True)

# ── Cache data & models ───────────────────────
@st.cache_data
def get_data():
    return load_data()

@st.cache_data
def get_models():
    df = get_data()
    results, X, y = train_all_models(df)
    return results, X, y

@st.cache_data
def get_taylor():
    df = get_data()
    std = taylor_standard(df)
    aug_implied, aug_coefs, aug_reg = taylor_augmented(df)
    iner_implied, iner_coefs, iner_reg = taylor_inertial(df)
    return std, aug_implied, aug_coefs, iner_implied, iner_coefs

# ── Sidebar navigation ────────────────────────
st.sidebar.markdown('<div class="sidebar-logo">🏦 BoZ Rate Platform</div>', unsafe_allow_html=True)
st.sidebar.markdown("*Central Bank Policy Analytics*")
st.sidebar.markdown("---")
st.sidebar.markdown("**Navigation**")
st.sidebar.page_link("app.py",                         label="📊 Dashboard Overview",    icon="📊")
st.sidebar.page_link("pages/2_Forecasting_Engine.py",  label="🔮 Forecasting Engine",    icon="🔮")
st.sidebar.page_link("pages/3_Taylor_Rule_Analysis.py",label="📐 Taylor Rule Analysis",  icon="📐")
st.sidebar.page_link("pages/4_Scenario_Analysis.py",   label="🎛️ Scenario Analysis",     icon="🎛️")
st.sidebar.page_link("pages/5_Model_Diagnostics.py",   label="🔬 Model Diagnostics",     icon="🔬")
st.sidebar.page_link("pages/6_MPC_Brief.py",           label="📋 MPC Brief",             icon="📋")
st.sidebar.markdown("---")
st.sidebar.caption(f"Inflation Target: **{INFLATION_TARGET}%**")

# ── Load ──────────────────────────────────────
df = get_data()
results, X, y = get_models()
std_implied, aug_implied, aug_coefs, iner_implied, iner_coefs = get_taylor()
latest = df.iloc[-1]
prev = df.iloc[-2]
best_name = get_best_model(results)

# ── Page header ───────────────────────────────
st.markdown("## 📊 Dashboard Overview")
st.markdown(f"*Data through **{latest['Month'].strftime('%B %Y')}** · Inflation target: {INFLATION_TARGET}%*")
st.markdown("---")

# ── KPI cards ────────────────────────────────
def delta_str(curr, prev, unit=""):
    d = curr - prev
    arrow = "▲" if d > 0 else "▼"
    color = "red" if d > 0 else "green"
    return f'<span class="metric-delta" style="color:{color}">{arrow} {abs(d):.2f}{unit} MoM</span>'

col1, col2, col3, col4, col5 = st.columns(5)
cards = [
    (col1, "BoZ Policy Rate", f"{latest['BoZ_Policy_Rate']:.2f}%",
     delta_str(latest['BoZ_Policy_Rate'], prev['BoZ_Policy_Rate'], "%")),
    (col2, "Inflation (Annual)", f"{latest['Inflation_Annual']:.1f}%",
     delta_str(latest['Inflation_Annual'], prev['Inflation_Annual'], "%")),
    (col3, "USD/ZMW", f"K{latest['USDZMW']:.3f}",
     delta_str(latest['USDZMW'], prev['USDZMW'])),
    (col4, "Avg Lending Rate", f"{latest['Average_Lending_Rate']:.2f}%",
     delta_str(latest['Average_Lending_Rate'], prev['Average_Lending_Rate'], "%")),
    (col5, "Interbank Rate", f"{latest['Weighted_Interbank_Rate']:.2f}%",
     delta_str(latest['Weighted_Interbank_Rate'], prev['Weighted_Interbank_Rate'], "%")),
]
for col, label, value, delta in cards:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta}
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Policy rate vs model-implied ─────────────
col_a, col_b = st.columns([2, 1])

with col_a:
    st.markdown('<div class="section-header">Policy Rate vs Model-Implied Rates</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Month"], y=df["BoZ_Policy_Rate"],
                             name="Actual Policy Rate", line=dict(color="#1a3a5c", width=2.5)))
    fig.add_trace(go.Scatter(x=df["Month"], y=aug_implied,
                             name="Augmented Taylor Rule", line=dict(color="#e63946", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=df["Month"], y=results[best_name]["fitted"],
                             name=f"ML ({best_name})", line=dict(color="#2a9d8f", width=1.5, dash="dash")))
    fig.add_hline(y=INFLATION_TARGET, line_dash="dot", line_color="#adb5bd",
                  annotation_text=f"Inflation Target {INFLATION_TARGET}%")
    fig.update_layout(height=350, margin=dict(t=10, b=20, l=0, r=0),
                      plot_bgcolor="white", paper_bgcolor="white",
                      legend=dict(orientation="h", y=-0.18),
                      yaxis_title="Rate (%)", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

with col_b:
    st.markdown('<div class="section-header">Current Signals</div>', unsafe_allow_html=True)
    current_rate = latest["BoZ_Policy_Rate"]
    aug_latest = aug_implied[-1]
    ml_latest = results[best_name]["fitted"][-1]
    blended = (aug_latest + ml_latest) / 2
    gap = current_rate - blended

    stance = "Tight" if gap > 0.75 else ("Accommodative" if gap < -0.75 else "Neutral")
    tag_cls = {"Tight": "tag-tight", "Neutral": "tag-neutral", "Accommodative": "tag-accomm"}[stance]

    st.markdown(f"""
    <div class="metric-card" style="margin-bottom:12px">
        <div class="metric-label">Taylor Rule Implied</div>
        <div class="metric-value">{aug_latest:.2f}%</div>
    </div>
    <div class="metric-card" style="margin-bottom:12px">
        <div class="metric-label">ML Implied ({best_name})</div>
        <div class="metric-value">{ml_latest:.2f}%</div>
    </div>
    <div class="metric-card" style="margin-bottom:12px">
        <div class="metric-label">Blended Signal</div>
        <div class="metric-value">{blended:.2f}%</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Policy Stance</div>
        <div style="margin-top:6px"><span class="{tag_cls}">{stance}</span></div>
        <div style="font-size:0.82rem;color:#6c757d;margin-top:6px">Gap: {gap:+.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Macro trend panels ─────────────────────────
st.markdown('<div class="section-header">Macroeconomic Trend Overview</div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

def mini_chart(col, x, y, title, color, yline=None):
    with col:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=y, fill="tozeroy",
                                  line=dict(color=color, width=1.8),
                                  fillcolor=color.replace(")", ",0.12)").replace("rgb", "rgba")))
        if yline:
            fig.add_hline(y=yline, line_dash="dot", line_color="red", line_width=1)
        fig.update_layout(title=dict(text=title, font=dict(size=13)),
                          height=200, margin=dict(t=30, b=10, l=0, r=0),
                          plot_bgcolor="white", paper_bgcolor="white",
                          showlegend=False, xaxis=dict(showticklabels=False))
        st.plotly_chart(fig, use_container_width=True)

mini_chart(col1, df["Month"], df["Inflation_Annual"], "Inflation (%)", "rgb(230,57,70)", INFLATION_TARGET)
mini_chart(col2, df["Month"], df["USDZMW"], "USD/ZMW Exchange Rate", "rgb(26,58,92)")
mini_chart(col3, df["Month"], df["Average_Lending_Rate"], "Avg Lending Rate (%)", "rgb(42,157,143)")

col4, col5, col6 = st.columns(3)
mini_chart(col4, df["Month"], df["Broad_Money_M2"] / 1e6, "Broad Money M2 (ZMW M)", "rgb(108,117,125)")
mini_chart(col5, df["Month"], df["Weighted_Interbank_Rate"], "Interbank Rate (%)", "rgb(255,159,28)")
mini_chart(col6, df["Month"], df["Actual_Ratio_%"], "Actual Ratio (%)", "rgb(76,175,80)")

st.markdown("---")
st.caption(f"Bank of Zambia Policy Rate Analytics Platform · Data: Jan 2013–{latest['Month'].strftime('%b %Y')} · {len(df)} observations")
