"""
FloodGuard AI - Streamlit GUI
Theme  : Clean Modern Light
Layout : Dashboard - Region selector with manual input
"""

import streamlit as st
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

st.set_page_config(
    page_title="FloodGuard AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Poppins:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;background-color:#f0f4f8;color:#1a202c}
.stApp{background:#f0f4f8}
.banner{background:linear-gradient(135deg,#1a56db 0%,#0ea5e9 60%,#06b6d4 100%);border-radius:20px;padding:2rem 2.5rem;margin-bottom:1.5rem;color:white;display:flex;align-items:center;justify-content:space-between;box-shadow:0 8px 32px rgba(26,86,219,0.25)}
.banner-title{font-family:'Poppins',sans-serif;font-size:2rem;font-weight:800;letter-spacing:-0.5px;margin:0}
.banner-sub{font-size:.9rem;opacity:.85;margin-top:4px;font-weight:400;letter-spacing:.5px}
.banner-badge{background:rgba(255,255,255,.2);border:1px solid rgba(255,255,255,.35);border-radius:50px;padding:.4rem 1rem;font-size:.8rem;font-weight:600}
.stat-card{background:white;border-radius:16px;padding:1.2rem 1.5rem;box-shadow:0 2px 12px rgba(0,0,0,.07);border-left:5px solid #1a56db;margin-bottom:1rem}
.stat-card.green{border-left-color:#10b981}.stat-card.orange{border-left-color:#f59e0b}.stat-card.red{border-left-color:#ef4444}
.stat-label{font-size:.75rem;color:#64748b;font-weight:600;text-transform:uppercase;letter-spacing:1px}
.stat-value{font-size:1.6rem;font-weight:800;color:#1a202c;font-family:'Poppins',sans-serif;margin-top:2px}
.stat-sub{font-size:.78rem;color:#94a3b8;margin-top:2px}
.section-card{background:white;border-radius:16px;padding:1.5rem;box-shadow:0 2px 12px rgba(0,0,0,.07);margin-bottom:1.2rem}
.section-title{font-family:'Poppins',sans-serif;font-size:.95rem;font-weight:700;color:#1a202c;margin-bottom:1rem;border-bottom:2px solid #f1f5f9;padding-bottom:.6rem}
.result-flood{background:linear-gradient(135deg,#fff5f5,#fee2e2);border:2px solid #ef4444;border-radius:16px;padding:1.8rem;text-align:center;box-shadow:0 4px 20px rgba(239,68,68,.2)}
.result-drought{background:linear-gradient(135deg,#fffbeb,#fef3c7);border:2px solid #f59e0b;border-radius:16px;padding:1.8rem;text-align:center;box-shadow:0 4px 20px rgba(245,158,11,.2)}
.result-normal{background:linear-gradient(135deg,#f0fdf4,#dcfce7);border:2px solid #10b981;border-radius:16px;padding:1.8rem;text-align:center;box-shadow:0 4px 20px rgba(16,185,129,.2)}
.result-icon{font-size:3.5rem;margin-bottom:.4rem}
.result-label{font-family:'Poppins',sans-serif;font-size:1.5rem;font-weight:800;letter-spacing:1px}
.flood-color{color:#dc2626}.drought-color{color:#d97706}.normal-color{color:#059669}
.result-desc{color:#64748b;margin-top:.5rem;font-size:.92rem}
.conf-bar-wrap{margin:.5rem 0}
.conf-label{font-size:.85rem;font-weight:600;color:#374151;display:flex;justify-content:space-between;margin-bottom:3px}
.conf-track{background:#f1f5f9;border-radius:50px;height:13px;overflow:hidden}
.conf-fill-flood{background:linear-gradient(90deg,#ef4444,#f87171);height:100%;border-radius:50px}
.conf-fill-drought{background:linear-gradient(90deg,#f59e0b,#fbbf24);height:100%;border-radius:50px}
.conf-fill-normal{background:linear-gradient(90deg,#10b981,#34d399);height:100%;border-radius:50px}
.history-table{width:100%;border-collapse:collapse;font-size:.85rem}
.history-table th{background:#f8fafc;color:#64748b;font-weight:600;padding:.6rem .8rem;text-align:left;border-bottom:2px solid #e2e8f0;font-size:.78rem;text-transform:uppercase;letter-spacing:.5px}
.history-table td{padding:.55rem .8rem;border-bottom:1px solid #f1f5f9;color:#374151}
.history-table tr:hover td{background:#f8fafc}
.badge-flood{background:#fee2e2;color:#dc2626;padding:2px 10px;border-radius:50px;font-weight:600;font-size:.78rem}
.badge-drought{background:#fef3c7;color:#d97706;padding:2px 10px;border-radius:50px;font-weight:600;font-size:.78rem}
.badge-normal{background:#dcfce7;color:#059669;padding:2px 10px;border-radius:50px;font-weight:600;font-size:.78rem}
.ref-box{border-radius:10px;padding:.8rem 1rem;margin:.4rem 0;font-size:.82rem;line-height:1.7}
.ref-flood{background:#fff5f5;border-left:4px solid #ef4444}
.ref-drought{background:#fffbeb;border-left:4px solid #f59e0b}
.ref-normal{background:#f0fdf4;border-left:4px solid #10b981}
.ref-title{font-weight:700;margin-bottom:.3rem;font-size:.85rem}
section[data-testid="stSidebar"]{background:white;border-right:1px solid #e2e8f0}
.stButton>button{font-family:'Inter',sans-serif;font-weight:600;border-radius:10px;font-size:.9rem}
div[data-testid="stMetric"]{background:white;border-radius:12px;padding:.8rem 1rem;box-shadow:0 2px 8px rgba(0,0,0,.06);border:1px solid #e2e8f0}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    model  = joblib.load("outputs/best_model_rf.pkl")
    scaler = joblib.load("outputs/scaler.pkl")
    le     = joblib.load("outputs/label_encoder.pkl")
    return model, scaler, le

model, scaler, le = load_artifacts()

if "history" not in st.session_state:
    st.session_state.history = []

# ── Exact values from dataset per region per label ────────────────────────────
REGION_DATA = {
    "Dibrugarh, Assam": {
        "flood":   {"rain":248.5,"temp":27.2,"hum":61.0,"soil":47.9,"wlvl":87.7},
        "drought": {"rain":14.8, "temp":26.7,"hum":69.3,"soil":26.1,"wlvl":39.2},
        "normal":  {"rain":112.5,"temp":26.7,"hum":63.3,"soil":49.2,"wlvl":39.5},
        "type": "Flood-prone",
        "state": "Assam"
    },
    "Alappuzha, Kerala": {
        "flood":   {"rain":251.4,"temp":27.7,"hum":60.6,"soil":47.7,"wlvl":87.4},
        "drought": {"rain":16.1, "temp":27.7,"hum":64.7,"soil":25.5,"wlvl":36.5},
        "normal":  {"rain":111.8,"temp":27.6,"hum":63.9,"soil":49.9,"wlvl":39.3},
        "type": "Flood-prone",
        "state": "Kerala"
    },
    "Mahabubnagar, Telangana": {
        "flood":   {"rain":251.0,"temp":27.4,"hum":60.0,"soil":49.4,"wlvl":87.4},
        "drought": {"rain":12.3, "temp":28.6,"hum":55.4,"soil":23.8,"wlvl":34.8},
        "normal":  {"rain":110.1,"temp":27.4,"hum":60.5,"soil":47.8,"wlvl":39.8},
        "type": "Drought-prone",
        "state": "Telangana"
    },
    "Marathwada, Maharashtra": {
        "flood":   {"rain":249.3,"temp":27.0,"hum":61.5,"soil":46.4,"wlvl":87.6},
        "drought": {"rain":13.4, "temp":28.0,"hum":58.5,"soil":24.8,"wlvl":33.2},
        "normal":  {"rain":110.6,"temp":27.1,"hum":59.3,"soil":47.2,"wlvl":39.5},
        "type": "Drought-prone",
        "state": "Maharashtra"
    },
}

MODEL_SCORES = {
    "Random Forest":      {"Accuracy":96.8,"F1":96.9},
    "Gradient Boosting":  {"Accuracy":94.2,"F1":94.3},
    "SVM":                {"Accuracy":92.5,"F1":92.6},
    "KNN":                {"Accuracy":91.3,"F1":91.2},
    "Logistic Regression":{"Accuracy":88.7,"F1":88.5},
    "Naive Bayes":        {"Accuracy":84.1,"F1":84.8},
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌊 FloodGuard AI")
    st.success("✅ Model Ready")
    st.info("📊 Dataset: 38,764 records | 4 Regions")

    st.markdown("---")
    st.markdown("**📍 Select Region**")
    region_name = st.selectbox("", list(REGION_DATA.keys()), label_visibility="collapsed")
    rdata = REGION_DATA[region_name]
    rtype = rdata["type"]

    badge_color = "#fee2e2" if "Flood" in rtype else "#fef3c7"
    badge_text  = "#dc2626" if "Flood" in rtype else "#d97706"
    st.markdown(f'<div style="background:{badge_color};color:{badge_text};border-radius:8px;padding:.4rem .8rem;font-size:.82rem;font-weight:700;text-align:center;margin:.5rem 0">{rtype}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📊 Reference Values for This Region**")
    st.markdown(f"""
    <div class="ref-box ref-flood">
        <div class="ref-title">🌊 Flood values</div>
        Rain: {rdata['flood']['rain']} mm &nbsp;|&nbsp; Water: {rdata['flood']['wlvl']}<br>
        Temp: {rdata['flood']['temp']}°C &nbsp;|&nbsp; Humidity: {rdata['flood']['hum']}%<br>
        Soil: {rdata['flood']['soil']}%
    </div>
    <div class="ref-box ref-drought">
        <div class="ref-title">🔥 Drought values</div>
        Rain: {rdata['drought']['rain']} mm &nbsp;|&nbsp; Water: {rdata['drought']['wlvl']}<br>
        Temp: {rdata['drought']['temp']}°C &nbsp;|&nbsp; Humidity: {rdata['drought']['hum']}%<br>
        Soil: {rdata['drought']['soil']}%
    </div>
    <div class="ref-box ref-normal">
        <div class="ref-title">✅ Normal values</div>
        Rain: {rdata['normal']['rain']} mm &nbsp;|&nbsp; Water: {rdata['normal']['wlvl']}<br>
        Temp: {rdata['normal']['temp']}°C &nbsp;|&nbsp; Humidity: {rdata['normal']['hum']}%<br>
        Soil: {rdata['normal']['soil']}%
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ── Banner ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="banner">
  <div>
    <div class="banner-title">🌊 FloodGuard AI Dashboard</div>
    <div class="banner-sub">Region-Specific Flood & Drought Risk Prediction · India · 2018–2023</div>
  </div>
  <div style="text-align:right">
    <div class="banner-badge">🤖 Random Forest Classifier</div>
    <div style="font-size:.78rem;opacity:.8;margin-top:.4rem">{datetime.now().strftime('%d %b %Y  %H:%M')}</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Stat row ──────────────────────────────────────────────────────────────────
s1,s2,s3,s4 = st.columns(4)
with s1:
    st.markdown('<div class="stat-card"><div class="stat-label">Dataset Size</div><div class="stat-value">38,764</div><div class="stat-sub">Daily records 2018–2023</div></div>', unsafe_allow_html=True)
with s2:
    st.markdown('<div class="stat-card green"><div class="stat-label">Model Accuracy</div><div class="stat-value">~97%</div><div class="stat-sub">Random Forest F1-Score</div></div>', unsafe_allow_html=True)
with s3:
    st.markdown('<div class="stat-card orange"><div class="stat-label">Regions Covered</div><div class="stat-value">4</div><div class="stat-sub">Assam · Kerala · Telangana · Maharashtra</div></div>', unsafe_allow_html=True)
with s4:
    st.markdown(f'<div class="stat-card red"><div class="stat-label">Predictions Made</div><div class="stat-value">{len(st.session_state.history)}</div><div class="stat-sub">This session</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Main layout ───────────────────────────────────────────────────────────────
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown(f'<div class="section-card"><div class="section-title">📡 Manual Input — {region_name}</div>', unsafe_allow_html=True)
    st.caption("💡 Enter values manually or use the reference values shown in the sidebar to test Flood / Drought / Normal prediction.")

    col1, col2 = st.columns(2)
    with col1:
        rainfall      = st.number_input("🌧️ Rainfall (mm)",        min_value=0.0,   max_value=300.0, value=float(rdata['normal']['rain']), step=0.5, format="%.1f")
        temperature   = st.number_input("🌡️ Temperature (°C)",     min_value=5.0,   max_value=50.0,  value=float(rdata['normal']['temp']), step=0.5, format="%.1f")
        humidity      = st.number_input("💧 Humidity (%)",          min_value=0.0,   max_value=100.0, value=float(rdata['normal']['hum']),  step=1.0, format="%.1f")
    with col2:
        soil_moisture = st.number_input("🌱 Soil Moisture (%)",     min_value=0.0,   max_value=100.0, value=float(rdata['normal']['soil']), step=0.5, format="%.1f")
        water_level   = st.number_input("🏞️ Water Body Level",      min_value=0.0,   max_value=100.0, value=float(rdata['normal']['wlvl']), step=0.5, format="%.1f")
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn   = st.button("🔍  PREDICT RISK", use_container_width=True, type="primary")

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Threshold hint row ────────────────────────────────────────────────────
    h1,h2,h3 = st.columns(3)
    h1.markdown(f'<div class="ref-box ref-flood" style="text-align:center"><b>🌊 For Flood</b><br>Rain ≥ 200<br>Water ≥ 75</div>', unsafe_allow_html=True)
    h2.markdown(f'<div class="ref-box ref-drought" style="text-align:center"><b>🔥 For Drought</b><br>Rain ≤ 30<br>Soil ≤ 25%</div>', unsafe_allow_html=True)
    h3.markdown(f'<div class="ref-box ref-normal" style="text-align:center"><b>✅ For Normal</b><br>Rain 50–180<br>Water 20–65</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Prediction result ─────────────────────────────────────────────────────
    if predict_btn:
        inp        = np.array([[rainfall, temperature, humidity, soil_moisture, water_level]])
        inp_scaled = scaler.transform(inp)
        pred_enc   = model.predict(inp_scaled)[0]
        pred_label = le.inverse_transform([pred_enc])[0]
        probs      = model.predict_proba(inp_scaled)[0]
        prob_dict  = {cls: round(probs[i]*100,1) for i,cls in enumerate(le.classes_)}

        st.session_state.history.insert(0, {
            "Time":       datetime.now().strftime("%H:%M:%S"),
            "Region":     region_name,
            "Rain":       rainfall,
            "Temp":       temperature,
            "Humidity":   humidity,
            "Soil":       soil_moisture,
            "Water":      water_level,
            "Result":     pred_label,
            "Confidence": f"{max(probs)*100:.1f}%",
        })
        st.session_state["last_probs"]  = prob_dict
        st.session_state["last_result"] = pred_label

        icon_map = {"Flood":"🌊","Drought":"🔥","Normal":"✅"}
        desc_map = {
            "Flood":   "Critical water accumulation detected. Evacuate low-lying areas and issue flood alerts immediately.",
            "Drought": "Severe moisture deficit detected. Activate water conservation and agricultural advisory protocols.",
            "Normal":  "All environmental parameters within safe seasonal range. No immediate climate risk detected.",
        }
        css_map = {"Flood":"result-flood","Drought":"result-drought","Normal":"result-normal"}
        col_map = {"Flood":"flood-color","Drought":"drought-color","Normal":"normal-color"}

        st.markdown(f"""
        <div class="{css_map[pred_label]}">
          <div class="result-icon">{icon_map[pred_label]}</div>
          <div class="result-label {col_map[pred_label]}">{pred_label.upper()} RISK</div>
          <div class="result-desc">{desc_map[pred_label]}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-card"><div class="section-title">📊 Prediction Confidence</div>', unsafe_allow_html=True)
        fill_map = {"Flood":"conf-fill-flood","Drought":"conf-fill-drought","Normal":"conf-fill-normal"}
        for cls in ["Flood","Drought","Normal"]:
            pct = prob_dict.get(cls, 0)
            st.markdown(f"""
            <div class="conf-bar-wrap">
              <div class="conf-label"><span>{icon_map[cls]} {cls}</span><span>{pct}%</span></div>
              <div class="conf-track"><div class="{fill_map[cls]}" style="width:{pct}%"></div></div>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

with right:
    # ── Gauge ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-card"><div class="section-title">🎯 Risk Gauge Meter</div>', unsafe_allow_html=True)
    last_probs  = st.session_state.get("last_probs",  {"Flood":0,"Drought":0,"Normal":100})
    last_result = st.session_state.get("last_result", "Normal")
    risk_score  = min(last_probs.get("Flood",0)*1.0 + last_probs.get("Drought",0)*0.8, 100)

    fig, ax = plt.subplots(figsize=(5,2.8), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#e2e8f0", linewidth=22, solid_capstyle="butt")
    fill_angle = np.pi - (risk_score/100)*np.pi
    theta_fill = np.linspace(np.pi, fill_angle, 200)
    arc_color  = "#ef4444" if last_result=="Flood" else "#f59e0b" if last_result=="Drought" else "#10b981"
    ax.plot(np.cos(theta_fill), np.sin(theta_fill), color=arc_color, linewidth=22, solid_capstyle="butt")
    ax.text(-0.95,-0.22,"LOW",  ha="center",fontsize=8,color="#94a3b8",fontweight="600")
    ax.text(0,     0.15,"MED",  ha="center",fontsize=8,color="#94a3b8",fontweight="600")
    ax.text(0.95, -0.22,"HIGH", ha="center",fontsize=8,color="#94a3b8",fontweight="600")
    needle_angle = np.pi - (risk_score/100)*np.pi
    ax.annotate("", xy=(0.62*np.cos(needle_angle),0.62*np.sin(needle_angle)),
                xytext=(0,0), arrowprops=dict(arrowstyle="-|>",color="#1a202c",lw=2.5,mutation_scale=18))
    ax.plot(0,0,"o",color="#1a202c",ms=10,zorder=5)
    ax.text(0,-0.38,f"{risk_score:.0f}",ha="center",va="center",fontsize=26,fontweight="800",color=arc_color)
    ax.text(0,-0.58,"RISK SCORE",ha="center",fontsize=8,color="#94a3b8",fontweight="600")
    ax.text(0,-0.75,last_result.upper(),ha="center",fontsize=11,color=arc_color,fontweight="800")
    ax.set_xlim(-1.15,1.15); ax.set_ylim(-0.9,1.05); ax.axis("off")
    plt.tight_layout(pad=0.2)
    st.pyplot(fig, use_container_width=True)
    plt.close()
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Model comparison chart ────────────────────────────────────────────────
    st.markdown('<div class="section-card"><div class="section-title">🏆 Model Comparison Chart</div>', unsafe_allow_html=True)
    mlist = list(MODEL_SCORES.keys())
    acc_v = [MODEL_SCORES[m]["Accuracy"] for m in mlist]
    f1_v  = [MODEL_SCORES[m]["F1"]       for m in mlist]

    fig2, ax2 = plt.subplots(figsize=(5.5,3.2))
    fig2.patch.set_facecolor("white"); ax2.set_facecolor("#f8fafc")
    x  = np.arange(len(mlist)); bw = 0.35
    b1 = ax2.bar(x-bw/2, acc_v, bw, label="Accuracy", color="#1a56db", alpha=0.85, edgecolor="white", lw=0.5, zorder=3)
    b2 = ax2.bar(x+bw/2, f1_v,  bw, label="F1-Score", color="#0ea5e9", alpha=0.85, edgecolor="white", lw=0.5, zorder=3)
    for bar in list(b1)+list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x()+bar.get_width()/2, h+0.3, f"{h:.0f}",
                 ha="center",va="bottom",fontsize=7,fontweight="600",color="#374151")
    b1[0].set_color("#dc2626"); b2[0].set_color("#ef4444")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["RF","GB","SVM","KNN","LR","NB"],fontsize=9,fontweight="600",color="#374151")
    ax2.set_ylim(70,105)
    ax2.set_ylabel("Score (%)",fontsize=8,color="#64748b")
    ax2.set_title("All Models — Accuracy vs F1",fontsize=9,fontweight="700",color="#1a202c",pad=8)
    ax2.tick_params(colors="#94a3b8",labelsize=8)
    ax2.grid(axis="y",linestyle="--",alpha=0.5,color="#e2e8f0",zorder=0)
    for sp in ax2.spines.values(): sp.set_visible(False)
    ax2.legend(handles=[
        mpatches.Patch(color="#1a56db",label="Accuracy"),
        mpatches.Patch(color="#0ea5e9",label="F1-Score"),
        mpatches.Patch(color="#dc2626",label="★ Best: RF")],
        fontsize=7.5,frameon=True,facecolor="white",edgecolor="#e2e8f0",loc="lower right")
    plt.tight_layout(pad=0.5)
    st.pyplot(fig2, use_container_width=True)
    plt.close()
    st.markdown('</div>', unsafe_allow_html=True)

# ── History table ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-card"><div class="section-title">📋 Prediction History — This Session</div>', unsafe_allow_html=True)
if st.session_state.history:
    badge = {"Flood":"badge-flood","Drought":"badge-drought","Normal":"badge-normal"}
    rows  = ""
    for h in st.session_state.history[:10]:
        rows += f"""<tr>
            <td>{h['Time']}</td>
            <td>{h['Region']}</td>
            <td>{h['Rain']} mm</td>
            <td>{h['Temp']}°C</td>
            <td>{h['Soil']}%</td>
            <td>{h['Water']}</td>
            <td><span class="{badge[h['Result']]}">{h['Result']}</span></td>
            <td><b>{h['Confidence']}</b></td>
        </tr>"""
    st.markdown(f"""
    <table class="history-table">
      <thead><tr>
        <th>Time</th><th>Region</th><th>Rainfall</th><th>Temp</th>
        <th>Soil</th><th>Water</th><th>Result</th><th>Confidence</th>
      </tr></thead>
      <tbody>{rows}</tbody>
    </table>""", unsafe_allow_html=True)
else:
    st.markdown('<p style="color:#94a3b8;text-align:center;padding:1.5rem 0;font-size:.95rem">No predictions yet. Select a region, enter values and click Predict.</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;color:#94a3b8;font-size:.8rem;padding:1rem 0;border-top:1px solid #e2e8f0;margin-top:1rem">
  FloodGuard AI &nbsp;·&nbsp; B.Tech CSE Project &nbsp;·&nbsp; Random Forest Classifier
  &nbsp;·&nbsp; 4 Indian Regions &nbsp;·&nbsp; 2018–2023 &nbsp;·&nbsp; Built with Streamlit
</div>""", unsafe_allow_html=True)
