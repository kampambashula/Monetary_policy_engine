"""
Page 3 — Taylor Rule Analysis
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import load_data, taylor_standard, taylor_augmented, taylor_inertial, INFLATION_TARGET

st.set_page_config(page_title="Taylor Rule Analysis", page_icon="📐", layout="wide")
st.markdown("""
<style>
.section-header{font-size:1.1rem;font-weight:700;color:#1a3a5c;
    border-bottom:2px solid #1a3a5c;padding-bottom:6px;margin-bottom:16px;}
.coef-card{background:white;border-radius:8px;padding:14px 18px;
    box-shadow:0 2px 6px rgba(0,0,0,0.08);margin-bottom:10px;}
.coef-label{font-size:0.78rem;color:#6c757d;text-transform:uppercase;}
.coef-value{font-size:1.4rem;font-weight:700;color:#1a3a5c;}
.coef-interp{font-size:0.82rem;color:#495057;margin-top:4px;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def get_data(): return load_data()
df = get_data()

std_implied = taylor_standard(df)
aug_implied, aug_coefs, aug_reg = taylor_augmented(df)
iner_implied, iner_coefs, iner_reg = taylor_inertial(df)

st.markdown("## 📐 Taylor Rule Analysis")
st.markdown("*Monetary policy rule estimation and policy deviation diagnostics*")
st.markdown("---")

rule_choice = st.radio("Select Rule", ["Standard Taylor", "Augmented Taylor", "Inertial Taylor"], horizontal=True)

implied_map = {
    "Standard Taylor": std_implied,
    "Augmented Taylor": aug_implied,
    "Inertial Taylor": iner_implied,
}
coefs_map = {
    "Standard Taylor": None,
    "Augmented Taylor": aug_coefs,
    "Inertial Taylor": iner_coefs,
}
chosen_implied = implied_map[rule_choice]
chosen_coefs = coefs_map[rule_choice]

st.markdown("<br>", unsafe_allow_html=True)

# ── Coefficients panel ────────────────────────
if chosen_coefs:
    st.markdown('<div class="section-header">Estimated Coefficients</div>', unsafe_allow_html=True)
    interp_map = {
        "const": "Equilibrium real rate intercept",
        "inflation_gap": "Inflation response (α): >1 satisfies Taylor Principle",
        "output_gap": "Output gap / conditions response (β)",
        "fx_change": "FX depreciation pass-through coefficient",
        "fci": "Financial conditions tightening response",
        "policy_lag": "Inertia / smoothing parameter (ρ): measures persistence",
    }
    cols = st.columns(len(chosen_coefs))
    for i, (key, val) in enumerate(chosen_coefs.items()):
        with cols[i % len(cols)]:
            interp = interp_map.get(key, "")
            taylor_ok = ""
            if key == "inflation_gap" and val > 1:
                taylor_ok = " ✅ Taylor Principle satisfied"
            elif key == "inflation_gap" and val <= 1:
                taylor_ok = " ⚠️ Taylor Principle not satisfied"
            st.markdown(f"""
            <div class="coef-card">
                <div class="coef-label">{key.replace('_', ' ').title()}</div>
                <div class="coef-value">{val:.4f}</div>
                <div class="coef-interp">{interp}{taylor_ok}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# ── Actual vs Rule chart ──────────────────────
st.markdown('<div class="section-header">Actual Policy Rate vs Rule-Implied Rate</div>', unsafe_allow_html=True)
deviation = df["BoZ_Policy_Rate"].values - chosen_implied

fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.65, 0.35], vertical_spacing=0.04)

fig.add_trace(go.Scatter(x=df["Month"], y=df["BoZ_Policy_Rate"],
                          name="Actual Policy Rate", line=dict(color="#1a3a5c", width=2.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=df["Month"], y=chosen_implied,
                          name=f"{rule_choice} Implied", line=dict(color="#e63946", width=2, dash="dash")), row=1, col=1)
fig.add_hline(y=INFLATION_TARGET, line_dash="dot", line_color="#adb5bd",
              annotation_text=f"Inflation Target {INFLATION_TARGET}%", row=1, col=1)

# Deviation bars
colors = ["#dc3545" if d > 0 else "#198754" for d in deviation]
fig.add_trace(go.Bar(x=df["Month"], y=deviation, name="Deviation (Actual − Implied)",
                     marker_color=colors, opacity=0.75), row=2, col=1)
fig.add_hline(y=0, line_color="#343a40", line_width=1, row=2, col=1)

fig.update_layout(height=520, margin=dict(t=10, b=20, l=0, r=0),
                  plot_bgcolor="white", paper_bgcolor="white",
                  legend=dict(orientation="h", y=-0.12))
fig.update_yaxes(title_text="Rate (%)", row=1, col=1)
fig.update_yaxes(title_text="Deviation (pp)", row=2, col=1)
st.plotly_chart(fig, use_container_width=True)

# ── Inflation gap vs implied rate scatter ─────
st.markdown('<div class="section-header">Inflation Gap vs Policy Response</div>', unsafe_allow_html=True)
col_a, col_b = st.columns(2)

with col_a:
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=df["Inflation_Gap"], y=chosen_implied,
        mode="markers", marker=dict(color=df["BoZ_Policy_Rate"], colorscale="Blues",
                                    showscale=True, size=7, opacity=0.8,
                                    colorbar=dict(title="Actual Rate")),
        text=df["Month"].dt.strftime("%b %Y"), hovertemplate="%{text}<br>Gap: %{x:.1f}<br>Implied: %{y:.2f}"
    ))
    # Trend line
    z = np.polyfit(df["Inflation_Gap"], chosen_implied, 1)
    p = np.poly1d(z)
    x_line = np.linspace(df["Inflation_Gap"].min(), df["Inflation_Gap"].max(), 100)
    fig2.add_trace(go.Scatter(x=x_line, y=p(x_line), mode="lines",
                               line=dict(color="#e63946", width=2), name="Trend"))
    fig2.add_vline(x=0, line_dash="dot", line_color="#6c757d")
    fig2.update_layout(title="Inflation Gap vs Implied Policy Rate",
                        height=320, margin=dict(t=30, b=20, l=0, r=0),
                        plot_bgcolor="white", paper_bgcolor="white",
                        xaxis_title="Inflation Gap (pp)", yaxis_title="Implied Rate (%)")
    st.plotly_chart(fig2, use_container_width=True)

with col_b:
    # Deviation distribution
    fig3 = go.Figure()
    fig3.add_trace(go.Histogram(x=deviation, nbinsx=30,
                                 marker_color="#1a3a5c", opacity=0.7))
    fig3.add_vline(x=0, line_dash="dash", line_color="#e63946")
    fig3.add_vline(x=np.mean(deviation), line_dash="dot", line_color="#2a9d8f",
                   annotation_text=f"Mean: {np.mean(deviation):.2f}pp")
    fig3.update_layout(title="Distribution of Policy Deviations",
                        height=320, margin=dict(t=30, b=20, l=0, r=0),
                        plot_bgcolor="white", paper_bgcolor="white",
                        xaxis_title="Deviation (pp)", yaxis_title="Frequency")
    st.plotly_chart(fig3, use_container_width=True)

# ── Stats ─────────────────────────────────────
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
stats = [
    ("Mean Deviation", f"{np.mean(deviation):+.3f} pp"),
    ("Std Dev of Deviations", f"{np.std(deviation):.3f} pp"),
    ("Max Over-tightening", f"{deviation.max():+.3f} pp"),
    ("Max Accommodation", f"{deviation.min():+.3f} pp"),
]
for col, (label, val) in zip([col1, col2, col3, col4], stats):
    with col:
        st.metric(label, val)
