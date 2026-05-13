"""
Page 5 — Model Diagnostics
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import load_data, train_all_models, get_best_model, FEATURE_COLS

st.set_page_config(page_title="Model Diagnostics", page_icon="🔬", layout="wide")
st.markdown("""
<style>
.section-header{font-size:1.1rem;font-weight:700;color:#1a3a5c;
    border-bottom:2px solid #1a3a5c;padding-bottom:6px;margin-bottom:16px;}
.model-card{background:white;border-radius:8px;padding:14px 18px;
    box-shadow:0 2px 6px rgba(0,0,0,0.08);border-left:4px solid #1a3a5c;margin-bottom:10px;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def get_data(): return load_data()
@st.cache_data
def get_models():
    df = get_data()
    return train_all_models(df)

df = get_data()
results, X, y = get_models()
best_name = get_best_model(results)

st.markdown("## 🔬 Model Diagnostics")
st.markdown("*Feature importance, residual analysis, and model comparison*")
st.markdown("---")

model_sel = st.selectbox("Select Model", list(results.keys()),
                          index=list(results.keys()).index(best_name))
selected = results[model_sel]

st.markdown("<br>", unsafe_allow_html=True)

# ── Performance comparison ────────────────────
st.markdown('<div class="section-header">Model Performance Comparison</div>', unsafe_allow_html=True)
comp_data = {nm: {"RMSE": r["rmse"], "MAE": r["mae"]} for nm, r in results.items()}
comp_df = pd.DataFrame(comp_data).T.reset_index().rename(columns={"index": "Model"})

fig_comp = go.Figure()
fig_comp.add_trace(go.Bar(x=comp_df["Model"], y=comp_df["RMSE"],
                           name="RMSE", marker_color="#1a3a5c"))
fig_comp.add_trace(go.Bar(x=comp_df["Model"], y=comp_df["MAE"],
                           name="MAE", marker_color="#2a9d8f"))
fig_comp.update_layout(height=250, barmode="group", margin=dict(t=10, b=20, l=0, r=0),
                        plot_bgcolor="white", paper_bgcolor="white",
                        legend=dict(orientation="h"), yaxis_title="Error (%)")
st.plotly_chart(fig_comp, use_container_width=True)

# ── Feature Importance ────────────────────────
col_fi, col_res = st.columns(2)

with col_fi:
    st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
    importance = selected["importance"]
    if importance:
        imp_df = pd.DataFrame(list(importance.items()), columns=["Feature", "Importance"])
        imp_df = imp_df.sort_values("Importance", ascending=True).tail(12)
        imp_df["Feature"] = imp_df["Feature"].str.replace("_", " ")
        fig_imp = go.Figure(go.Bar(
            x=imp_df["Importance"], y=imp_df["Feature"],
            orientation="h", marker_color="#1a3a5c",
            marker=dict(color=imp_df["Importance"],
                        colorscale=[[0, "#a8d8ea"], [0.5, "#1a3a5c"], [1, "#0a1628"]])
        ))
        fig_imp.update_layout(height=360, margin=dict(t=10, b=20, l=0, r=0),
                               plot_bgcolor="white", paper_bgcolor="white",
                               xaxis_title="Importance Score")
        st.plotly_chart(fig_imp, use_container_width=True)
    else:
        st.info("Feature importance not available for this model.")

with col_res:
    st.markdown('<div class="section-header">Residuals Analysis</div>', unsafe_allow_html=True)
    residuals = y.values - selected["fitted"]

    fig_res = make_subplots(rows=2, cols=1, vertical_spacing=0.08,
                             subplot_titles=["Residuals Over Time", "Residual Distribution"])
    fig_res.add_trace(go.Scatter(x=df["Month"], y=residuals, mode="markers+lines",
                                  marker=dict(color="#1a3a5c", size=4), line=dict(width=0.8),
                                  name="Residual"), row=1, col=1)
    fig_res.add_hline(y=0, line_color="#e63946", line_dash="dash", row=1, col=1)

    fig_res.add_trace(go.Histogram(x=residuals, nbinsx=25,
                                    marker_color="#2a9d8f", opacity=0.8, name="Distribution"), row=2, col=1)
    fig_res.add_vline(x=0, line_color="#e63946", line_dash="dash", row=2, col=1)
    fig_res.update_layout(height=360, margin=dict(t=30, b=20, l=0, r=0),
                           plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
    st.plotly_chart(fig_res, use_container_width=True)

# ── Actual vs Predicted ───────────────────────
st.markdown('<div class="section-header">Actual vs Fitted — {model}'.replace("{model}", model_sel) + '</div>', unsafe_allow_html=True)

fig_avp = go.Figure()
fig_avp.add_trace(go.Scatter(x=df["Month"], y=y.values,
                               name="Actual", line=dict(color="#1a3a5c", width=2.5)))
fig_avp.add_trace(go.Scatter(x=df["Month"], y=selected["fitted"],
                               name="Fitted", line=dict(color="#e63946", width=1.8, dash="dash")))
fig_avp.add_trace(go.Scatter(
    x=list(df["Month"]) + list(reversed(list(df["Month"]))),
    y=list(selected["fitted"] + selected["rmse"]) + list(reversed(list(selected["fitted"] - selected["rmse"]))),
    fill="toself", fillcolor="rgba(230,57,70,0.08)",
    line=dict(color="rgba(230,57,70,0)"), name="±1 RMSE Band"
))
fig_avp.update_layout(height=300, margin=dict(t=10, b=20, l=0, r=0),
                       plot_bgcolor="white", paper_bgcolor="white",
                       legend=dict(orientation="h", y=-0.2), yaxis_title="Rate (%)")
st.plotly_chart(fig_avp, use_container_width=True)

# ── Residual stats ────────────────────────────
st.markdown("---")
c1, c2, c3, c4, c5 = st.columns(5)
stats = [
    ("RMSE (CV)", f"{selected['rmse']:.4f}"),
    ("MAE (CV)", f"{selected['mae']:.4f}"),
    ("Mean Residual", f"{np.mean(residuals):.4f}"),
    ("Std Residual", f"{np.std(residuals):.4f}"),
    ("Max Abs Residual", f"{np.max(np.abs(residuals)):.4f}"),
]
for col, (label, val) in zip([c1, c2, c3, c4, c5], stats):
    with col:
        st.metric(label, val)

# ── Feature correlation ────────────────────────
st.markdown("<br>")
st.markdown('<div class="section-header">Feature Correlation with Policy Rate</div>', unsafe_allow_html=True)
feat_cols = [c for c in FEATURE_COLS if c in df.columns and c != "BoZ_Policy_Rate"]
corrs = df[feat_cols + ["BoZ_Policy_Rate"]].corr()["BoZ_Policy_Rate"].drop("BoZ_Policy_Rate")
corrs = corrs.sort_values()

fig_corr = go.Figure(go.Bar(
    x=corrs.values, y=corrs.index.str.replace("_", " "),
    orientation="h",
    marker=dict(color=corrs.values,
                colorscale=[[0, "#dc3545"], [0.5, "#f8f9fa"], [1, "#1a3a5c"]],
                cmin=-1, cmax=1)
))
fig_corr.update_layout(height=350, margin=dict(t=10, b=20, l=0, r=0),
                        plot_bgcolor="white", paper_bgcolor="white",
                        xaxis_title="Pearson Correlation", xaxis=dict(range=[-1, 1]))
st.plotly_chart(fig_corr, use_container_width=True)
