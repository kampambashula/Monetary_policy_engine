"""
Page 6 — MPC Brief / Report Page (CRITICAL)
Policy-grade executive briefing for the Monetary Policy Committee
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils import (
    load_data, train_all_models, taylor_augmented, forecast_ml,
    get_best_model, classify_policy_gap, generate_policy_direction,
    generate_mpc_paragraph, INFLATION_TARGET
)

def generate_pdf_brief(data: dict) -> bytes:
    """Generate a polished 1-2 page MPC Brief PDF using ReportLab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable)
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT, TA_JUSTIFY
    import io

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=18*mm, rightMargin=18*mm,
                            topMargin=14*mm, bottomMargin=14*mm)

    # ── Colours ──────────────────────────────────
    NAVY    = colors.HexColor("#1a3a5c")
    RED     = colors.HexColor("#e63946")
    TEAL    = colors.HexColor("#2a9d8f")
    AMBER   = colors.HexColor("#ff9f1c")
    LGREY   = colors.HexColor("#f8f9fa")
    MGREY   = colors.HexColor("#dee2e6")
    DGREY   = colors.HexColor("#6c757d")
    WHITE   = colors.white
    BLACK   = colors.HexColor("#212529")

    signal_color = {"Hold": colors.HexColor("#2e7d32"),
                    "Hike": colors.HexColor("#e53935"),
                    "Cut":  colors.HexColor("#1565c0")}.get(data["direction"], NAVY)

    stance_color = {"Tight": RED, "Neutral": TEAL, "Accommodative": AMBER}.get(data["stance"], DGREY)

    # ── Styles ────────────────────────────────────
    def style(name, **kwargs):
        s = ParagraphStyle(name, **kwargs)
        return s

    S = getSampleStyleSheet()
    body    = style("body",    fontName="Helvetica",       fontSize=8,   leading=12,  textColor=BLACK,  alignment=TA_LEFT)
    bodyJ   = style("bodyJ",   fontName="Helvetica",       fontSize=8,   leading=12,  textColor=BLACK,  alignment=TA_JUSTIFY)
    small   = style("small",   fontName="Helvetica",       fontSize=6.5, leading=9,   textColor=DGREY)
    section = style("section", fontName="Helvetica-Bold",  fontSize=6.5, leading=8,   textColor=NAVY,   spaceAfter=2, spaceBefore=8)
    kv_key  = style("kv_key",  fontName="Helvetica",       fontSize=7,   leading=10,  textColor=DGREY)
    kv_val  = style("kv_val",  fontName="Helvetica-Bold",  fontSize=10,  leading=13,  textColor=NAVY)
    action_s= style("action",  fontName="Helvetica-Bold",  fontSize=16,  leading=20,  textColor=signal_color)
    summ    = style("summ",    fontName="Helvetica",        fontSize=8,   leading=13,  textColor=BLACK,  alignment=TA_JUSTIFY)

    story = []

    # ── 1. HEADER BANNER ─────────────────────────
    header_data = [[
        Paragraph('<font color="white"><b>🏦  CENTRAL BANK</b></font><br/>'
                  '<font color="#a8d8ea" size="7">MONETARY POLICY COMMITTEE — POLICY RATE DECISION BRIEF</font>', 
                  style("hdr", fontName="Helvetica-Bold", fontSize=11, leading=16, textColor=WHITE)),
        Paragraph(f'<font color="white" size="7">{data["today_str"]}</font><br/>'
                  f'<font color="#a8d8ea" size="6">Data through {data["data_through"]}</font>',
                  style("hdr2", fontName="Helvetica", fontSize=7, leading=11, textColor=WHITE, alignment=TA_RIGHT)),
    ]]
    header_tbl = Table(header_data, colWidths=["70%", "30%"])
    header_tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,-1), NAVY),
        ("ROWPADDING",  (0,0), (-1,-1), 10),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("ROUNDEDCORNERS", [5]),
    ]))
    story.append(header_tbl)

    # Powered-by line
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph(
        f'<font color="#6c757d">Powered by <b>NSMEBE TECHNOLOGIES</b> · BoZ Policy Analytics Platform · '
        f'Best Model: {data["best_name"]} (RMSE: {data["rmse"]:.3f}pp)</font>',
        style("powered", fontName="Helvetica", fontSize=6, leading=8, textColor=DGREY, alignment=TA_CENTER)
    ))
    story.append(Spacer(1, 3*mm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=MGREY))
    story.append(Spacer(1, 2*mm))

    # ── 2. TWO-COLUMN TOP SECTION ─────────────────
    # Left: Macro Snapshot   |   Right: Model Signals
    def kv_block(label, value, delta="", val_color=NAVY):
        return [
            Paragraph(label.upper(), kv_key),
            Paragraph(f'<font color="#{val_color.hexval()[2:]}">{value}</font>', kv_val),
            Paragraph(delta, small) if delta else Spacer(1, 1),
        ]

    snap_items = [
        ("BoZ Policy Rate",    f'{data["current_rate"]:.2f}%',  "",                          NAVY),
        ("Inflation (Annual)", f'{data["inflation"]:.1f}%',
         f'Gap: {data["inflation"] - INFLATION_TARGET:+.1f}pp vs {INFLATION_TARGET:.0f}% target',
         RED if data["inflation"] > INFLATION_TARGET else TEAL),
        ("USD / ZMW",          f'K{data["usdzmw"]:.3f}',
         f'3m change: {data["fx_change"]:+.2f}%',
         RED if data["fx_change"] > 2 else BLACK),
        ("Broad Money M2",     f'K{data["m2_raw"]/1e6:.1f}M',
         f'Growth: {data["m2"]:.1f}%', BLACK),
        ("Avg Lending Rate",   f'{data["avg_lending"]:.2f}%',   "", BLACK),
        ("Interbank Rate",     f'{data["interbank"]:.2f}%',      "", BLACK),
    ]

    signal_items = [
        ("Taylor Rule Implied",  f'{data["taylor_latest"]:.2f}%',  "Augmented Taylor Rule",   RED),
        ("ML Implied",           f'{data["ml_latest"]:.2f}%',       data["best_name"],         TEAL),
        ("Blended Signal",       f'{data["blended"]:.2f}%',         "Taylor + ML Average",     AMBER),
        ("6-Month Outlook",      f'{data["ml_fc_6m"]:.2f}%',        "Forward projection",      DGREY),
    ]

    def mini_kv(label, value, sub, val_color):
        return Paragraph(
            f'<font size="6" color="#6c757d">{label.upper()}</font><br/>'
            f'<font size="10" color="#{val_color.hexval()[2:]}"><b>{value}</b></font><br/>'
            f'<font size="6" color="#6c757d">{sub}</font>',
            style("mk", fontName="Helvetica", fontSize=7, leading=11, textColor=BLACK)
        )

    snap_cells  = [[mini_kv(*s) for s in snap_items[:3]],
                   [mini_kv(*s) for s in snap_items[3:]]]
    signal_cells= [[mini_kv(*s) for s in signal_items[:2]],
                   [mini_kv(*s) for s in signal_items[2:]]]

    snap_tbl = Table(snap_cells, colWidths=["33%","33%","34%"])
    snap_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), LGREY),
        ("ROWPADDING", (0,0), (-1,-1), 5),
        ("GRID",       (0,0), (-1,-1), 0.3, MGREY),
        ("VALIGN",     (0,0), (-1,-1), "TOP"),
    ]))

    signal_tbl = Table(signal_cells, colWidths=["50%","50%"])
    signal_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), LGREY),
        ("ROWPADDING", (0,0), (-1,-1), 5),
        ("GRID",       (0,0), (-1,-1), 0.3, MGREY),
        ("VALIGN",     (0,0), (-1,-1), "TOP"),
    ]))

    col_w = doc.width
    two_col = Table([[
        Table([[Paragraph("§1  MACROECONOMIC SNAPSHOT", section)], [snap_tbl]],
              colWidths=[col_w * 0.54]),
        Table([[Paragraph("§2  MODEL-BASED POLICY SIGNAL", section)], [signal_tbl]],
              colWidths=[col_w * 0.44]),
    ]], colWidths=[col_w * 0.56, col_w * 0.44])
    two_col.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (1,0),(1,0), 8)]))
    story.append(two_col)
    story.append(Spacer(1, 2*mm))
    story.append(HRFlowable(width="100%", thickness=0.3, color=MGREY))

    # ── 3. POLICY GAP + DIRECTION (side by side) ──
    story.append(Spacer(1, 2*mm))

    gap_txt = (f'Current rate <b>{data["current_rate"]:.2f}%</b> is '
               f'{"above" if data["gap"] > 0 else "below"} blended signal '
               f'<b>{data["blended"]:.2f}%</b> by <b>{abs(data["gap"]):.2f}pp</b>. '
               f'Rate range: <b>{data["rate_range_low"]:.2f}%–{data["rate_range_high"]:.2f}%</b>.')

    gap_cell = Table([
        [Paragraph("§3  POLICY GAP & STANCE", section)],
        [Paragraph(
            f'<font size="18" color="#{stance_color.hexval()[2:]}"><b>{data["stance"]}</b></font>',
            style("stance", fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=stance_color)
        )],
        [Paragraph(gap_txt, body)],
    ])

    dir_cell = Table([
        [Paragraph("§5  SUGGESTED POLICY DIRECTION", section)],
        [Paragraph(data["action"], action_s)],
        [Paragraph(data["justification"], body)],
    ])

    gap_dir = Table([[gap_cell, dir_cell]], colWidths=[col_w*0.44, col_w*0.56])
    gap_dir.setStyle(TableStyle([
        ("VALIGN",       (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING",  (1,0), (1,0),   10),
        ("BACKGROUND",   (1,0), (1,0),   colors.HexColor(
            {"Hold":"#f1f8f1","Hike":"#fff3f3","Cut":"#f0f4ff"}.get(data["direction"],"#f8f9fa")
        )),
        ("ROUNDEDCORNERS", [4]),
        ("BOX",          (1,0), (1,0),   0.5, signal_color),
        ("ROWPADDING",   (1,0), (1,0),   8),
    ]))
    story.append(gap_dir)
    story.append(Spacer(1, 2*mm))
    story.append(HRFlowable(width="100%", thickness=0.3, color=MGREY))

    # ── 4. KEY DRIVERS (2×2 grid) ────────────────
    story.append(Spacer(1, 1*mm))
    story.append(Paragraph("§4  KEY DRIVERS", section))

    risk_cls = {"High":"#c0392b","Medium":"#e65100","Low":"#1b5e20"}
    drivers = [
        ("Inflation",
         f'At <b>{data["inflation"]:.1f}%</b>, inflation is <b>{"above" if data["inflation"]>INFLATION_TARGET else "below"}</b> '
         f'the {INFLATION_TARGET:.0f}% target by <b>{abs(data["inflation"]-INFLATION_TARGET):.1f}pp</b>. '
         + ('Upside price pressures remain.' if data["inflation"]>INFLATION_TARGET+2 else 'Trajectory improving.' if data["inflation"]>INFLATION_TARGET else 'Below target — supports easing.'),
         risk_cls[data["inf_risk"]]),
        ("Exchange Rate",
         f'Kwacha at <b>K{data["usdzmw"]:.3f}/USD</b>. 3-month move: <b>{data["fx_change"]:+.2f}%</b>. '
         + ('Depreciation adds to imported inflation.' if data["fx_change"]>2 else 'Appreciation providing price relief.' if data["fx_change"]<-2 else 'Rate broadly stable.'),
         risk_cls[data["fx_risk"]]),
        ("Liquidity / M2",
         f'M2 growth at <b>{data["m2"]:.1f}%</b>. '
         + ('Elevated liquidity may amplify inflation.' if data["m2"]>15 else 'Liquidity broadly balanced.' if data["m2"]>8 else 'Subdued liquidity — credit constraints possible.'),
         risk_cls[data["liq_risk"]]),
        ("Financial Conditions",
         f'Lending rate <b>{data["avg_lending"]:.2f}%</b>, interbank <b>{data["interbank"]:.2f}%</b>. '
         f'Spread: <b>{data["avg_lending"]-data["interbank"]:.2f}pp</b>. '
         + ('Elevated spread signals tight credit.' if data["avg_lending"]-data["interbank"]>15 else 'Spread within normal range.'),
         "#495057"),
    ]

    driver_cells = []
    for i in range(0, 4, 2):
        row = []
        for label, text, col_hex in drivers[i:i+2]:
            row.append(Paragraph(
                f'<font size="6.5" color="#{NAVY.hexval()[2:]}"><b>{label.upper()}</b></font>  '
                f'<font size="6" color="{col_hex}">●</font><br/>'
                f'<font size="7.5">{text}</font>',
                style("drv", fontName="Helvetica", fontSize=7.5, leading=11, textColor=BLACK)
            ))
        driver_cells.append(row)

    drv_tbl = Table(driver_cells, colWidths=[col_w*0.5 - 3, col_w*0.5 - 3])
    drv_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), LGREY),
        ("GRID",       (0,0), (-1,-1), 0.3, MGREY),
        ("ROWPADDING", (0,0), (-1,-1), 6),
        ("VALIGN",     (0,0), (-1,-1), "TOP"),
    ]))
    story.append(drv_tbl)
    story.append(Spacer(1, 2*mm))
    story.append(HRFlowable(width="100%", thickness=0.3, color=MGREY))

    # ── 5. RISKS ──────────────────────────────────
    story.append(Spacer(1, 1*mm))
    story.append(Paragraph("§6  RISKS TO THE OUTLOOK", section))

    risk_data = [
        [
            Paragraph(f'<font color="{risk_cls[data["inf_risk"]]}"><b>Inflation: {data["inf_risk"]}</b></font>', body),
            Paragraph(f'<font color="{risk_cls[data["fx_risk"]]}"><b>FX Volatility: {data["fx_risk"]}</b></font>', body),
            Paragraph(f'<font color="{risk_cls[data["liq_risk"]]}"><b>Liquidity: {data["liq_risk"]}</b></font>', body),
            Paragraph('<font color="#e65100"><b>External Demand: Medium</b></font>', body),
            Paragraph('<font color="#e65100"><b>Fiscal Trajectory: Medium</b></font>', body),
        ]
    ]
    risk_tbl = Table(risk_data, colWidths=[col_w/5]*5)
    risk_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), LGREY),
        ("ROWPADDING", (0,0), (-1,-1), 5),
        ("GRID",       (0,0), (-1,-1), 0.3, MGREY),
        ("ALIGN",      (0,0), (-1,-1), "CENTER"),
    ]))
    story.append(risk_tbl)
    story.append(Spacer(1, 2*mm))
    story.append(HRFlowable(width="100%", thickness=0.3, color=MGREY))

    # ── 6. MPC SUMMARY PARAGRAPH ──────────────────
    story.append(Spacer(1, 1*mm))
    story.append(Paragraph("§7  FINAL MPC-STYLE SUMMARY", section))
    story.append(Paragraph(data["mpc_paragraph"], summ))
    story.append(Spacer(1, 3*mm))
    story.append(HRFlowable(width="100%", thickness=1, color=NAVY))

    # ── FOOTER ────────────────────────────────────
    story.append(Spacer(1, 2*mm))
    footer_data = [[
        Paragraph(
            f'<font color="#6c757d"><b>NSMEBE TECHNOLOGIES</b> · BoZ Policy Rate Analytics Platform</font>',
            style("fl", fontName="Helvetica-Bold", fontSize=6.5, textColor=DGREY)
        ),
        Paragraph(
            f'<font color="#6c757d">Generated: {data["today_str"]}  |  '
            f'Model: {data["best_name"]} (RMSE: {data["rmse"]:.3f}pp)  |  '
            f'Obs: {data["n_obs"]}  |  nsembe.online</font>',
            style("fr", fontName="Helvetica", fontSize=6, textColor=DGREY, alignment=TA_RIGHT)
        ),
    ]]
    footer_tbl = Table(footer_data, colWidths=["45%","55%"])
    footer_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), LGREY),
        ("ROWPADDING", (0,0), (-1,-1), 5),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(footer_tbl)

    doc.build(story)
    buf.seek(0)
    return buf.read()


st.set_page_config(page_title="MPC Brief", page_icon="📋", layout="wide")

st.markdown("""
<style>
/* ── Global ── */
[data-testid="stAppViewContainer"] { background-color: #f0f2f5; }

/* ── Brief container ── */
.brief-container {
    background: white;
    border-radius: 10px;
    padding: 36px 44px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.10);
    max-width: 960px;
    margin: 0 auto;
}
/* ── Header band ── */
.brief-header {
    background: #1a3a5c;
    border-radius: 8px;
    padding: 20px 28px;
    margin-bottom: 28px;
    color: white;
}
.brief-title { font-size: 1.55rem; font-weight: 800; letter-spacing: 0.03em; }
.brief-subtitle { font-size: 0.85rem; opacity: 0.8; margin-top: 2px; }
.brief-stamp {
    font-size: 0.75rem; background: rgba(255,255,255,0.15);
    padding: 4px 12px; border-radius: 20px; display: inline-block; margin-top: 8px;
}

/* ── Section headings ── */
.brief-section {
    font-size: 0.72rem; font-weight: 700; color: #1a3a5c;
    text-transform: uppercase; letter-spacing: 0.12em;
    border-bottom: 1.5px solid #dee2e6;
    padding-bottom: 4px; margin-bottom: 14px; margin-top: 28px;
}

/* ── Data snapshot grid ── */
.snap-grid { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 4px; }
.snap-item {
    flex: 1; min-width: 130px;
    background: #f8f9fa; border-radius: 8px;
    padding: 12px 16px; border-top: 3px solid #1a3a5c;
}
.snap-label { font-size: 0.7rem; color: #6c757d; text-transform: uppercase; letter-spacing: 0.06em; }
.snap-value { font-size: 1.25rem; font-weight: 700; color: #1a3a5c; margin-top: 2px; }
.snap-delta { font-size: 0.75rem; margin-top: 2px; }

/* ── Signal band ── */
.signal-band {
    border-radius: 8px;
    padding: 16px 22px;
    margin: 8px 0;
    display: flex; align-items: center; gap: 16px;
}
.signal-action { font-size: 1.8rem; font-weight: 800; }
.signal-sub { font-size: 0.87rem; line-height: 1.5; color: #495057; }

/* ── Risk row ── */
.risk-row { display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0; }
.risk-pill {
    border-radius: 20px; padding: 5px 14px;
    font-size: 0.78rem; font-weight: 600;
}
.risk-high   { background: #fff0f0; color: #c0392b; border: 1.5px solid #e57373; }
.risk-medium { background: #fff8e1; color: #e65100; border: 1.5px solid #ffb74d; }
.risk-low    { background: #f0fff4; color: #1b5e20; border: 1.5px solid #81c784; }

/* ── Summary paragraph ── */
.summary-box {
    background: #f0f4f8;
    border-left: 4px solid #1a3a5c;
    border-radius: 0 8px 8px 0;
    padding: 18px 22px;
    font-size: 0.93rem;
    line-height: 1.7;
    color: #2c3e50;
}

/* ── Footnote ── */
.brief-footnote {
    font-size: 0.72rem; color: #adb5bd;
    text-align: center; margin-top: 28px; padding-top: 16px;
    border-top: 1px solid #dee2e6;
}
</style>
""", unsafe_allow_html=True)


# ── Cache ──────────────────────────────────────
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
prev = df.iloc[-2]

# ── Compute signals ───────────────────────────
current_rate = float(latest["BoZ_Policy_Rate"])
taylor_latest = float(aug_implied[-1])
ml_latest = float(results[best_name]["fitted"][-1])
blended = (taylor_latest + ml_latest) / 2

# Forecast (6m)
fc6 = forecast_ml(results[best_name]["model"], df, horizon=6)
ml_fc_6m = float(fc6["Forecast"].iloc[-1])
blended_fc_6m = (taylor_latest + ml_fc_6m) / 2

rate_range_low = min(taylor_latest, ml_latest)
rate_range_high = max(taylor_latest, ml_latest)

stance, gap = classify_policy_gap(current_rate, blended)
inflation = float(latest["Inflation_Annual"])
usdzmw = float(latest["USDZMW"])
m2 = float(latest["M2_Growth"]) if not np.isnan(latest["M2_Growth"]) else 0.0
fx_change = float(latest["FX_Change_3m"]) if not np.isnan(latest["FX_Change_3m"]) else 0.0

direction, action, justification = generate_policy_direction(
    current_rate, blended, inflation,
    fx_change=fx_change, m2_growth=m2
)

mpc_paragraph = generate_mpc_paragraph(
    df, current_rate, taylor_latest, ml_fc_6m, best_name,
    direction, action, stance
)

today_str = datetime.now().strftime("%d %B %Y")
meeting_ref = f"MPC Meeting Reference · {today_str}"

# Colour logic
signal_colors = {
    "Hold": ("#e8f5e9", "#1b5e20", "#2e7d32"),
    "Hike": ("#fff3e0", "#e65100", "#e53935"),
    "Cut":  ("#e3f2fd", "#0d47a1", "#1565c0"),
}
bg, fg, act_color = signal_colors.get(direction, signal_colors["Hold"])

stance_colors = {
    "Tight": "#dc3545",
    "Neutral": "#198754",
    "Accommodative": "#fd7e14",
}
stance_color = stance_colors.get(stance, "#6c757d")

# Inflation risk level
inf_risk = "High" if inflation > INFLATION_TARGET + 5 else ("Medium" if inflation > INFLATION_TARGET else "Low")
fx_risk = "High" if abs(fx_change) > 5 else ("Medium" if abs(fx_change) > 2 else "Low")
liq_risk = "High" if m2 > 20 else ("Medium" if m2 > 12 else "Low")
risk_class = {"High": "risk-high", "Medium": "risk-medium", "Low": "risk-low"}

def delta_html(curr, prev_val, unit="", invert=False):
    d = curr - prev_val
    if d == 0: return f'<span style="color:#6c757d">— unchanged</span>'
    arrow = "▲" if d > 0 else "▼"
    col = "red" if (d > 0 and not invert) else "green"
    return f'<span style="color:{col}">{arrow} {abs(d):.2f}{unit}</span>'


# ─────────────────────────────────────────────
# RENDER BRIEF
# ─────────────────────────────────────────────
st.markdown("## 📋 MPC Brief")
st.markdown("*Monetary Policy Committee Decision-Support Briefing*")
st.markdown("---")

html = f"""
<div class="brief-container">

  <!-- HEADER -->
  <div class="brief-header">
    <div class="brief-title">🏦 Central Bank — MONETARY POLICY COMMITTEE</div>
    <div class="brief-subtitle">Policy Rate Decision Brief · Nsembe Technologies</div>
    <div><span class="brief-stamp">📅 {meeting_ref}</span>
         <span class="brief-stamp" style="margin-left:8px">📊 Data through {latest['Month'].strftime('%B %Y')}</span>
         <span class="brief-stamp" style="margin-left:8px">🤖 {best_name} (Best Model · RMSE: {results[best_name]['rmse']:.3f})</span>
    </div>
  </div>

  <!-- 1. DATA SNAPSHOT -->
  <div class="brief-section">§1 · Latest Macroeconomic Snapshot</div>
  <div class="snap-grid">
    <div class="snap-item">
      <div class="snap-label">BoZ Policy Rate</div>
      <div class="snap-value">{current_rate:.2f}%</div>
      <div class="snap-delta">{delta_html(current_rate, float(prev['BoZ_Policy_Rate']), '%')}</div>
    </div>
    <div class="snap-item">
      <div class="snap-label">Inflation (Annual)</div>
      <div class="snap-value">{inflation:.1f}%</div>
      <div class="snap-delta">{delta_html(inflation, float(prev['Inflation_Annual']), '%')}</div>
    </div>
    <div class="snap-item">
      <div class="snap-label">Inflation Gap</div>
      <div class="snap-value">{inflation - INFLATION_TARGET:+.1f} pp</div>
      <div class="snap-delta" style="color:{'#dc3545' if inflation > INFLATION_TARGET else '#198754'}">
        vs {INFLATION_TARGET:.0f}% target
      </div>
    </div>
    <div class="snap-item">
      <div class="snap-label">USD / ZMW</div>
      <div class="snap-value">K{usdzmw:.3f}</div>
      <div class="snap-delta">{delta_html(usdzmw, float(prev['USDZMW']), '', invert=True)}</div>
    </div>
    <div class="snap-item">
      <div class="snap-label">Broad Money M2</div>
      <div class="snap-value">K{latest['Broad_Money_M2']/1e6:.1f}M</div>
      <div class="snap-delta">{delta_html(m2, 0.0, '% growth')}</div>
    </div>
    <div class="snap-item">
      <div class="snap-label">Avg Lending Rate</div>
      <div class="snap-value">{latest['Average_Lending_Rate']:.2f}%</div>
      <div class="snap-delta">{delta_html(float(latest['Average_Lending_Rate']), float(prev['Average_Lending_Rate']), '%')}</div>
    </div>
    <div class="snap-item">
      <div class="snap-label">Interbank Rate</div>
      <div class="snap-value">{latest['Weighted_Interbank_Rate']:.2f}%</div>
      <div class="snap-delta">{delta_html(float(latest['Weighted_Interbank_Rate']), float(prev['Weighted_Interbank_Rate']), '%')}</div>
    </div>
  </div>

  <!-- 2. MODEL SIGNAL -->
  <div class="brief-section">§2 · Model-Based Policy Signal</div>
  <div class="snap-grid">
    <div class="snap-item" style="border-top-color:#e63946">
      <div class="snap-label">Taylor Rule Implied</div>
      <div class="snap-value" style="color:#e63946">{taylor_latest:.2f}%</div>
      <div class="snap-delta">Augmented Taylor Rule</div>
    </div>
    <div class="snap-item" style="border-top-color:#2a9d8f">
      <div class="snap-label">ML Implied ({best_name})</div>
      <div class="snap-value" style="color:#2a9d8f">{ml_latest:.2f}%</div>
      <div class="snap-delta">In-sample fitted</div>
    </div>
    <div class="snap-item" style="border-top-color:#ff9f1c">
      <div class="snap-label">Blended Signal</div>
      <div class="snap-value" style="color:#ff9f1c">{blended:.2f}%</div>
      <div class="snap-delta">Taylor + ML average</div>
    </div>
    <div class="snap-item" style="border-top-color:#6c757d">
      <div class="snap-label">6-Month ML Outlook</div>
      <div class="snap-value" style="color:#6c757d">{ml_fc_6m:.2f}%</div>
      <div class="snap-delta">Forward projection</div>
    </div>
  </div>
  <div style="background:#f8f9fa;border-radius:6px;padding:10px 16px;margin-top:10px;font-size:0.88rem;color:#495057">
    📌 <strong>Model-implied policy rate range: {rate_range_low:.2f}% – {rate_range_high:.2f}%</strong>
    &nbsp;·&nbsp; Current rate: {current_rate:.2f}% &nbsp;·&nbsp; Gap to blended: {gap:+.2f} pp
  </div>

  <!-- 3. POLICY GAP -->
  <div class="brief-section">§3 · Policy Gap Analysis</div>
  <div style="display:flex;align-items:center;gap:18px;padding:12px 0">
    <div style="font-size:2.5rem;font-weight:800;color:{stance_color}">{stance}</div>
    <div style="font-size:0.9rem;color:#495057;line-height:1.7">
      The current policy rate of <strong>{current_rate:.2f}%</strong> is
      {'<strong>above</strong>' if gap > 0 else '<strong>below</strong>'}
      the model-implied blended rate of <strong>{blended:.2f}%</strong>
      by <strong>{abs(gap):.2f} pp</strong>.<br>
      {'This suggests monetary policy is <strong>tighter</strong> than model estimates indicate is warranted.' if stance == 'Tight' else
       'This suggests monetary policy is broadly <strong>aligned</strong> with model estimates.' if stance == 'Neutral' else
       'This suggests monetary policy is <strong>more accommodative</strong> than model estimates indicate.'}
    </div>
  </div>

  <!-- 4. KEY DRIVERS -->
  <div class="brief-section">§4 · Key Drivers of Policy Assessment</div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:4px">
    <div style="background:#f8f9fa;border-radius:8px;padding:12px 16px">
      <div style="font-size:0.72rem;color:#6c757d;text-transform:uppercase;font-weight:700">Inflation Dynamics</div>
      <div style="font-size:0.88rem;color:#2c3e50;margin-top:4px">
        Inflation at <strong>{inflation:.1f}%</strong> is <strong>{'above' if inflation > INFLATION_TARGET else 'below'}</strong>
        the {INFLATION_TARGET:.0f}% target by <strong>{abs(inflation - INFLATION_TARGET):.1f} pp</strong>.
        {'Inflationary pressures remain a primary concern for monetary tightening.' if inflation > INFLATION_TARGET + 2
         else 'The inflation trajectory is moving toward target.' if inflation > INFLATION_TARGET
         else 'Inflation is within or below target, supporting an easing bias.'}
      </div>
    </div>
    <div style="background:#f8f9fa;border-radius:8px;padding:12px 16px">
      <div style="font-size:0.72rem;color:#6c757d;text-transform:uppercase;font-weight:700">Exchange Rate Pressure</div>
      <div style="font-size:0.88rem;color:#2c3e50;margin-top:4px">
        The kwacha stands at K<strong>{usdzmw:.3f}</strong>/USD with a 3-month change of
        <strong>{fx_change:+.2f}%</strong>.
        {'Persistent depreciation adds to imported inflation risks.' if fx_change > 2
         else 'Appreciation in the kwacha provides some relief on import prices.' if fx_change < -2
         else 'Exchange rate movements are contained and within manageable bounds.'}
      </div>
    </div>
    <div style="background:#f8f9fa;border-radius:8px;padding:12px 16px">
      <div style="font-size:0.72rem;color:#6c757d;text-transform:uppercase;font-weight:700">Liquidity & Money Supply</div>
      <div style="font-size:0.88rem;color:#2c3e50;margin-top:4px">
        Broad money (M2) growth of <strong>{m2:.1f}%</strong> indicates
        <strong>{'elevated' if m2 > 15 else 'moderate' if m2 > 8 else 'subdued'}</strong> liquidity conditions.
        {'Excess liquidity could amplify inflationary pressures.' if m2 > 15
         else 'Liquidity conditions appear broadly balanced.' if m2 > 8
         else 'Tight liquidity conditions may warrant monitoring for credit constraints.'}
      </div>
    </div>
    <div style="background:#f8f9fa;border-radius:8px;padding:12px 16px">
      <div style="font-size:0.72rem;color:#6c757d;text-transform:uppercase;font-weight:700">Financial Conditions</div>
      <div style="font-size:0.88rem;color:#2c3e50;margin-top:4px">
        Average lending rate at <strong>{latest['Average_Lending_Rate']:.2f}%</strong> and interbank rate
        at <strong>{latest['Weighted_Interbank_Rate']:.2f}%</strong>.
        The lending-interbank spread of <strong>{latest['Average_Lending_Rate'] - latest['Weighted_Interbank_Rate']:.2f} pp</strong>
        {'is elevated, suggesting tight credit conditions.' if latest['Average_Lending_Rate'] - latest['Weighted_Interbank_Rate'] > 15
         else 'is within normal bounds.'}
      </div>
    </div>
  </div>

  <!-- 5. POLICY DIRECTION -->
  <div class="brief-section">§5 · Suggested Policy Direction</div>
  <div class="signal-band" style="background:{bg}; border-left: 5px solid {act_color}; border-radius: 8px;">
    <div class="signal-action" style="color:{act_color}; min-width: 200px;">📢 {action}</div>
    <div class="signal-sub">{justification}</div>
  </div>

  <!-- 6. RISKS -->
  <div class="brief-section">§6 · Risks to the Outlook</div>
  <div class="risk-row">
    <span class="risk-pill {risk_class[inf_risk]}">🔥 Inflation Risk: {inf_risk}</span>
    <span class="risk-pill {risk_class[fx_risk]}">💱 FX Volatility Risk: {fx_risk}</span>
    <span class="risk-pill {risk_class[liq_risk]}">💧 Liquidity Shock Risk: {liq_risk}</span>
    <span class="risk-pill risk-medium">🌍 External Demand Uncertainty: Medium</span>
    <span class="risk-pill risk-medium">📉 Fiscal Trajectory Risk: Medium</span>
  </div>
  <div style="font-size:0.82rem;color:#6c757d;margin-top:8px">
    Risk assessments are model-derived from current macroeconomic indicators and should be supplemented with qualitative judgment.
  </div>

  <!-- 7. SUMMARY -->
  <div class="brief-section">§7 · Final MPC-Style Summary</div>
  <div class="summary-box">{mpc_paragraph}</div>

  <!-- FOOTNOTE -->
  <div class="brief-footnote">
    This brief is generated by the BoZ Policy Rate Analytics Platform using Taylor Rule estimation and machine learning models
    trained on {len(df)} monthly observations (Jan 2013–{latest['Month'].strftime('%b %Y')}).
    Best model: <strong>{best_name}</strong> (CV RMSE: {results[best_name]['rmse']:.3f}pp, MAE: {results[best_name]['mae']:.3f}pp).
    Inflation target: {INFLATION_TARGET:.0f}%. For internal analytical use only — not for public release.
  </div>

</div>
"""

st.markdown(html, unsafe_allow_html=True)

# ── Export controls ────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
col_dl1, col_dl2, col_dl3 = st.columns([1, 1, 2])

with col_dl1:
    # ── PDF BRIEF ──────────────────────────
    pdf_data = {
        "today_str":      today_str,
        "data_through":   latest["Month"].strftime("%B %Y"),
        "best_name":      best_name,
        "rmse":           results[best_name]["rmse"],
        "n_obs":          len(df),
        "current_rate":   current_rate,
        "inflation":      inflation,
        "usdzmw":         usdzmw,
        "fx_change":      fx_change,
        "m2":             m2,
        "m2_raw":         float(latest["Broad_Money_M2"]),
        "avg_lending":    float(latest["Average_Lending_Rate"]),
        "interbank":      float(latest["Weighted_Interbank_Rate"]),
        "taylor_latest":  taylor_latest,
        "ml_latest":      ml_latest,
        "blended":        blended,
        "ml_fc_6m":       ml_fc_6m,
        "rate_range_low": rate_range_low,
        "rate_range_high":rate_range_high,
        "gap":            gap,
        "stance":         stance,
        "direction":      direction,
        "action":         action,
        "justification":  justification,
        "inf_risk":       inf_risk,
        "fx_risk":        fx_risk,
        "liq_risk":       liq_risk,
        "mpc_paragraph":  mpc_paragraph,
    }
    pdf_bytes = generate_pdf_brief(pdf_data)
    st.download_button(
        "📄 Download PDF Brief",
        data=pdf_bytes,
        file_name=f"BoZ_MPC_Brief_{datetime.now().strftime('%Y%m%d')}.pdf",
        mime="application/pdf",
        use_container_width=True,
        type="primary",
    )

with col_dl2:
    # Forecast CSV
    fc_export = fc6.copy()
    fc_export["Month"] = fc_export["Month"].dt.strftime("%Y-%m")
    fc_export["Taylor_Implied"] = taylor_latest
    fc_export["Blended_Forecast"] = (fc_export["Forecast"] + taylor_latest) / 2
    fc_export = fc_export.rename(columns={"Forecast": f"{best_name}_Forecast"})
    st.download_button("📥 Download Forecast CSV", fc_export.to_csv(index=False),
                       file_name=f"BoZ_Forecast_{datetime.now().strftime('%Y%m%d')}.csv",
                       mime="text/csv", use_container_width=True)

with col_dl3:
    st.caption(f"*Brief generated at {datetime.now().strftime('%H:%M:%S')} · "
               f"Best model: **{best_name}** (RMSE: {results[best_name]['rmse']:.3f}pp) · "
               f"Data: {len(df)} observations · Powered by **NSEMBE TECHNOLOGIES***")