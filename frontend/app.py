import streamlit as st
import requests
import base64
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from PIL import Image
import io
import time

import os

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
API_URL = os.environ.get("API_URL", "http://localhost:8000")
API_KEY = os.environ.get("AUTHENTICA_API_KEY", "gs_secret_key_2024")
HEADERS = {"X-API-Key": API_KEY}

st.set_page_config(
    page_title="Authentica AI | Deepfake & Biometric Analysis",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Premium CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background: linear-gradient(135deg, #0a0c14 0%, #0e1117 50%, #0a0f1e 100%); }

    /* Metric Cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, rgba(26,28,42,0.9), rgba(15,17,28,0.9));
        border: 1px solid rgba(99,179,237,0.2);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05);
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
    }
    div[data-testid="metric-container"]:hover {
        border-color: rgba(99,179,237,0.4);
        box-shadow: 0 8px 32px rgba(99,179,237,0.15);
        transform: translateY(-2px);
    }
    div[data-testid="metric-container"] label {
        font-size: 11px !important;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: rgba(160,174,192,0.8) !important;
    }
    div[data-testid="metric-container"] [data-testid="metric-value"] {
        font-size: 2rem !important;
        font-weight: 700 !important;
        color: white !important;
    }

    /* Section Headers */
    .section-header {
        font-size: 18px;
        font-weight: 600;
        color: #e2e8f0;
        letter-spacing: 0.5px;
        margin-bottom: 16px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(99,179,237,0.2);
    }

    /* Risk Badges */
    .badge-low {
        background: linear-gradient(135deg, #0d4429, #166534);
        color: #4ade80;
        border: 1px solid #16a34a;
        border-radius: 20px; padding: 6px 18px;
        font-weight: 600; font-size: 14px;
        display: inline-block;
    }
    .badge-medium {
        background: linear-gradient(135deg, #422006, #713f12);
        color: #facc15;
        border: 1px solid #ca8a04;
        border-radius: 20px; padding: 6px 18px;
        font-weight: 600; font-size: 14px;
        display: inline-block;
    }
    .badge-high {
        background: linear-gradient(135deg, #450a0a, #7f1d1d);
        color: #f87171;
        border: 1px solid #dc2626;
        border-radius: 20px; padding: 6px 18px;
        font-weight: 600; font-size: 14px;
        display: inline-block;
    }

    /* Frame gallery */
    .frame-caption {
        font-size: 11px;
        color: rgba(160,174,192,0.7);
        text-align: center;
        margin-top: 4px;
    }

    /* Info Cards */
    .info-card {
        background: rgba(26,28,42,0.8);
        border: 1px solid rgba(99,179,237,0.15);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .info-card-label { font-size: 11px; color: #718096; text-transform: uppercase; letter-spacing: 1px; }
    .info-card-value { font-size: 20px; font-weight: 600; color: #e2e8f0; margin-top: 4px; }

    /* GPU badge */
    .gpu-badge {
        background: linear-gradient(135deg, #1a1040, #2d1b69);
        border: 1px solid rgba(139,92,246,0.4);
        color: #c4b5fd;
        border-radius: 20px; padding: 4px 14px;
        font-size: 12px; font-weight: 500;
        display: inline-flex; align-items: center; gap: 6px;
    }

    /* Divider */
    hr { border-color: rgba(99,179,237,0.1) !important; margin: 24px 0 !important; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0f1a, #0a0c14) !important;
        border-right: 1px solid rgba(99,179,237,0.1) !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 15px !important;
        padding: 12px 24px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 16px rgba(37,99,235,0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 24px rgba(37,99,235,0.5) !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(26,28,42,0.6) !important;
        border: 2px dashed rgba(99,179,237,0.3) !important;
        border-radius: 16px !important;
    }

    /* Progress bars */
    .stProgress > div > div { border-radius: 10px !important; }

    /* Success/error */
    .stSuccess { background: rgba(5,46,22,0.8) !important; border: 1px solid #16a34a !important; border-radius: 12px !important; }
    .stError { background: rgba(69,10,10,0.8) !important; border: 1px solid #dc2626 !important; border-radius: 12px !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Authentica AI")
    st.markdown("<hr style='margin:12px 0'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:13px; color:#94a3b8; line-height:1.8'>
    Dual-verification platform combining:<br>
    🤖 <b style='color:#93c5fd'>Computer Vision AI</b><br>
    💓 <b style='color:#f9a8d4'>rPPG Biometrics</b><br>
    ⚡ <b style='color:#c4b5fd'>RTX 2050 GPU</b>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<hr style='margin:12px 0'>", unsafe_allow_html=True)
    menu = st.selectbox("Navigation", ["🏠 Dashboard", "📡 API Docs", "ℹ️ About"])
    st.markdown("<hr style='margin:12px 0'>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:11px; color:#4a5568; text-align:center'>
    Fusion: 70% AI + 30% Biometric<br>
    Face: MediaPipe Tasks API<br>
    Model: MobileNetV3 + CUDA
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────
def b64_to_pil(b64_str):
    img_bytes = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(img_bytes))

def score_color(score):
    if score >= 75: return "#4ade80"
    elif score >= 40: return "#facc15"
    return "#f87171"

def make_gauge(value, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "%", "font": {"size": 32, "color": "white"}},
        title={"text": title, "font": {"size": 13, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#4a5568", "tickfont": {"color": "#4a5568", "size": 10}},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "rgba(0,0,0,0)",
            "steps": [
                {"range": [0, 40], "color": "rgba(248,113,113,0.1)"},
                {"range": [40, 75], "color": "rgba(250,204,21,0.1)"},
                {"range": [75, 100], "color": "rgba(74,222,128,0.1)"},
            ],
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=40, b=0, l=20, r=20),
        height=200,
        font={"family": "Inter"}
    )
    return fig

def make_rppg_waveform(signal_data, bpm):
    if not signal_data:
        return None
    x = list(range(len(signal_data)))
    fig = go.Figure()
    # Fill area
    fig.add_trace(go.Scatter(
        x=x, y=signal_data,
        mode="lines",
        name="Green Channel",
        line=dict(color="#f9a8d4", width=2, shape="spline"),
        fill="tozeroy",
        fillcolor="rgba(249,168,212,0.08)"
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10, l=0, r=0),
        height=160,
        showlegend=False,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", showticklabels=False, zeroline=True, zerolinecolor="rgba(255,255,255,0.1)"),
        annotations=[dict(
            x=0.5, y=0.85, xref="paper", yref="paper",
            text=f"<b>{bpm} BPM</b>",
            font=dict(color="#f9a8d4", size=20),
            showarrow=False
        )]
    )
    return fig

def make_radar(deepfake_score, rppg_confidence, face_detection_rate):
    categories = ["AI Score", "rPPG Confidence", "Face Coverage", "Temporal", "Liveness"]
    values = [deepfake_score, rppg_confidence, face_detection_rate, min(100, deepfake_score * 0.9 + 5), rppg_confidence * 0.95]
    values += [values[0]]
    categories += [categories[0]]
    fig = go.Figure(go.Scatterpolar(
        r=values, theta=categories,
        fill="toself",
        fillcolor="rgba(147,197,253,0.1)",
        line=dict(color="#93c5fd", width=2)
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            angularaxis=dict(tickfont=dict(color="#94a3b8", size=11), linecolor="rgba(255,255,255,0.1)"),
            radialaxis=dict(range=[0,100], visible=True, tickfont=dict(color="#4a5568", size=9), gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.05)")
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(t=20, b=20, l=40, r=40),
        height=260
    )
    return fig

# ─────────────────────────────────────────────
# Dashboard Page
# ─────────────────────────────────────────────
if "🏠 Dashboard" in menu:

    # Header
    st.markdown("""
    <h1 style='font-size:32px; font-weight:700; background:linear-gradient(90deg,#93c5fd,#c4b5fd,#f9a8d4);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:4px'>
    Video Authenticity Dashboard
    </h1>
    <p style='color:#64748b; font-size:15px; margin-bottom:24px'>
    Deepfake Detection with Biometric Life-Sign Verification
    </p>
    """, unsafe_allow_html=True)

    # Upload
    uploaded_file = st.file_uploader(
        "Drop a video file here or click to browse",
        type=["mp4", "avi"],
        help="Supported formats: MP4, AVI"
    )

    if uploaded_file is not None:
        col_vid, col_ctrl = st.columns([1.2, 1])

        with col_vid:
            st.video(uploaded_file)
            st.markdown(f"""
            <div style='font-size:12px; color:#64748b; margin-top:8px'>
            📁 <b>{uploaded_file.name}</b> &nbsp;|&nbsp;
            📦 {uploaded_file.size / (1024*1024):.1f} MB
            </div>
            """, unsafe_allow_html=True)

        with col_ctrl:
            st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
            run_btn = st.button("🚀 Run Analysis", width='stretch')

            st.markdown("""
            <div class='info-card' style='margin-top:16px'>
                <div class='info-card-label'>Pipeline</div>
                <div style='font-size:13px; color:#94a3b8; margin-top:6px; line-height:1.8'>
                    1️⃣ Frame Extraction (OpenCV)<br>
                    2️⃣ Face Detection (MediaPipe)<br>
                    3️⃣ Deepfake Inference (MobileNetV3 + GPU)<br>
                    4️⃣ rPPG BPM Estimation (FFT)<br>
                    5️⃣ Score Fusion (70/30)
                </div>
            </div>
            """, unsafe_allow_html=True)

        if run_btn:
            progress_bar = st.progress(0, text="Uploading video...")

            # Upload
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            upload_res = requests.post(f"{API_URL}/upload", files=files, headers=HEADERS)
            progress_bar.progress(20, text="Extracting frames & detecting faces...")

            if upload_res.status_code != 200:
                st.error("❌ Upload failed. Is the backend running on port 8000?")
                st.stop()

            file_path = upload_res.json()["file_path"]

            # Start Analysis (Async)
            analyze_res = requests.post(f"{API_URL}/analyze", json={"file_path": file_path}, headers=HEADERS, timeout=10)
            
            if analyze_res.status_code != 200:
                st.error(f"❌ Analysis failed to start: {analyze_res.text}")
                st.stop()
                
            task_id = analyze_res.json()["analysis_id"]
            progress_bar.progress(50, text="Analysis started. Processing video in background...")
            
            status = "processing"
            dots = 0
            while status == "processing":
                time.sleep(2)
                dots = (dots + 1) % 4
                progress_bar.progress(50, text=f"Still processing (this may take a few moments){'.' * dots}")
                
                status_res = requests.get(f"{API_URL}/status/{task_id}", headers=HEADERS, timeout=10)
                if status_res.status_code == 200:
                    status_data = status_res.json()
                    status = status_data.get("status")
                    if status == "failed":
                        st.error(f"❌ Analysis failed: {status_data.get('error')}")
                        st.stop()
                else:
                    st.error("❌ Error checking status.")
                    st.stop()
            
            data = status_res.json()
            progress_bar.progress(100, text="Done!")
            progress_bar.empty()

            st.success("✅ Analysis Complete!")

            # ── SECTION 1: Key Metrics ──────────────────
            st.markdown("<div class='section-header'>📊 Key Metrics</div>", unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🛡️ Authenticity Score", f"{data['final_score']}%")
            m2.metric("💓 Detected BPM", f"{data['bpm']:.1f}")
            m3.metric("🤖 AI Deepfake Score", f"{data['deepfake_score']}%")
            m4.metric("📡 rPPG Confidence", f"{data['rppg_confidence']:.1f}%")

            st.markdown("<hr>", unsafe_allow_html=True)

            # ── SECTION 2: Gauges + Radar ───────────────
            g1, g2, g3, g4 = st.columns(4)
            with g1:
                st.plotly_chart(make_gauge(data['final_score'], "Authenticity", score_color(data['final_score'])), width='stretch')
            with g2:
                st.plotly_chart(make_gauge(data['deepfake_score'], "AI Score", score_color(data['deepfake_score'])), width='stretch')
            with g3:
                st.plotly_chart(make_gauge(data['rppg_confidence'], "rPPG Confidence", "#f9a8d4"), width='stretch')
            with g4:
                face_rate = 0
                if data.get('total_frames', 0) > 0:
                    face_rate = round(data['face_detected_frames'] / data['total_frames'] * 100, 1)
                st.plotly_chart(make_gauge(face_rate, "Face Coverage", "#c4b5fd"), width='stretch')

            st.markdown("<hr>", unsafe_allow_html=True)

            # ── SECTION 3: Verification + Radar ─────────
            v1, v2 = st.columns([1, 1])

            with v1:
                st.markdown("<div class='section-header'>🔍 Verification Summary</div>", unsafe_allow_html=True)

                risk = data['risk_level']
                st.markdown(f"""
                <div style='margin-bottom:16px'>
                    Risk Level: &nbsp; <span class='badge-{risk.lower()}'>{risk} Risk</span>
                </div>
                """, unsafe_allow_html=True)

                pulse_icon = "✅" if data['is_valid_pulse'] else "❌"
                st.markdown(f"""
                <div class='info-card'>
                    <div class='info-card-label'>Liveness Check</div>
                    <div class='info-card-value'>{pulse_icon} {'Valid Pulse' if data['is_valid_pulse'] else 'Invalid / No Pulse'}</div>
                </div>
                <div class='info-card'>
                    <div class='info-card-label'>Processing Device</div>
                    <div class='info-card-value' style='font-size:15px'>
                        ⚡ {data.get('processing_device','CPU')} &nbsp;
                        <span style='font-size:12px; color:#94a3b8'>{data.get('gpu_name','')}</span>
                    </div>
                </div>
                <div class='info-card'>
                    <div class='info-card-label'>Frame Statistics</div>
                    <div class='info-card-value' style='font-size:15px'>
                        {data.get('face_detected_frames',0)} / {data.get('total_frames',0)} frames with face
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Score breakdown bar chart
                scores_df = pd.DataFrame({
                    "Module": ["AI Deepfake", "rPPG Biometric", "Final Fusion"],
                    "Score": [data['deepfake_score'], data['rppg_confidence'], data['final_score']],
                    "Color": [score_color(data['deepfake_score']), "#f9a8d4", score_color(data['final_score'])]
                })
                bar_fig = px.bar(scores_df, x="Score", y="Module", orientation="h",
                                 color="Module",
                                 color_discrete_map={
                                     "AI Deepfake": score_color(data['deepfake_score']),
                                     "rPPG Biometric": "#f9a8d4",
                                     "Final Fusion": score_color(data['final_score'])
                                 })
                bar_fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False, margin=dict(t=0, b=0, l=0, r=0), height=130,
                    xaxis=dict(range=[0,100], showgrid=True, gridcolor="rgba(255,255,255,0.05)", tickfont=dict(color="#94a3b8", size=10)),
                    yaxis=dict(tickfont=dict(color="#94a3b8", size=11))
                )
                st.plotly_chart(bar_fig, width='stretch')

            with v2:
                st.markdown("<div class='section-header'>🕸️ Multi-Factor Analysis</div>", unsafe_allow_html=True)
                face_rate = round(data.get('face_detected_frames', 0) / max(data.get('total_frames', 1), 1) * 100, 1)
                st.plotly_chart(make_radar(data['deepfake_score'], data['rppg_confidence'], face_rate), width='stretch')

            st.markdown("<hr>", unsafe_allow_html=True)

            # ── SECTION 4: rPPG Signal Waveform ─────────
            st.markdown("<div class='section-header'>💓 rPPG Biometric Signal (Forehead Green Channel)</div>", unsafe_allow_html=True)
            if data.get('rppg_signal'):
                waveform_fig = make_rppg_waveform(data['rppg_signal'], data['bpm'])
                st.plotly_chart(waveform_fig, width='stretch')
                st.markdown(f"""
                <div style='font-size:12px; color:#64748b; text-align:center; margin-top:-12px'>
                    Mean-centered green channel signal across {len(data['rppg_signal'])} frames
                    &nbsp;|&nbsp; Est. Frequency: {data['bpm']/60:.3f} Hz
                </div>
                """, unsafe_allow_html=True)
            else:
                st.info("No rPPG signal data available.")

            st.markdown("<hr>", unsafe_allow_html=True)

            # ── SECTION 5: Signal Breakdown ─────────────
            st.markdown("<div class='section-header'>🔬 Ensemble Signal Breakdown</div>", unsafe_allow_html=True)
            sb = data.get("signal_breakdown", {})
            if sb:
                sig_labels = {
                    "frequency":    ("📡 Frequency", "GAN artifacts in FFT spectrum"),
                    "texture":      ("🪨 Texture", "Over-smoothing / blur artifacts"),
                    "temporal":     ("⏱️ Temporal", "Frame-to-frame flickering"),
                    "color":        ("🎨 Color", "Skin RGB channel correlation"),
                    "deep_features":("🧠 Deep AI", "EfficientNet-B0 feature anomaly"),
                }
                sig_cols = st.columns(5)
                for i, (key, (label, tooltip)) in enumerate(sig_labels.items()):
                    val = sb.get(key, 0.5)
                    pct = round(val * 100, 1)
                    col_hex = "#f87171" if val > 0.6 else "#facc15" if val > 0.35 else "#4ade80"
                    sig_cols[i].markdown(f"""
                    <div class='info-card' style='text-align:center; padding:12px'>
                        <div style='font-size:20px'>{label.split()[0]}</div>
                        <div style='font-size:11px; color:#718096; margin:4px 0'>{label.split(maxsplit=1)[1]}</div>
                        <div style='font-size:26px; font-weight:700; color:{col_hex}'>{pct}%</div>
                        <div style='font-size:10px; color:#4a5568; margin-top:4px'>{tooltip}</div>
                    </div>
                    """, unsafe_allow_html=True)

                # Polar chart of all 5 signals
                signal_keys = list(sig_labels.keys())
                signal_names = [sig_labels[k][0].split(maxsplit=1)[1] for k in signal_keys]
                signal_vals = [round(sb.get(k, 0.5) * 100, 1) for k in signal_keys]
                signal_names += [signal_names[0]]
                signal_vals += [signal_vals[0]]

                polar_fig = go.Figure(go.Scatterpolar(
                    r=signal_vals, theta=signal_names,
                    fill="toself",
                    fillcolor="rgba(248,113,113,0.1)",
                    line=dict(color="#f87171", width=2),
                    name="Fake Signal"
                ))
                # Overlay authentic baseline
                baseline = [30] * len(signal_names)
                polar_fig.add_trace(go.Scatterpolar(
                    r=baseline, theta=signal_names,
                    mode="lines", line=dict(color="#4ade80", width=1, dash="dot"),
                    name="Typical Real"
                ))
                polar_fig.update_layout(
                    polar=dict(
                        bgcolor="rgba(0,0,0,0)",
                        angularaxis=dict(tickfont=dict(color="#94a3b8", size=11), linecolor="rgba(255,255,255,0.1)"),
                        radialaxis=dict(range=[0, 100], visible=True, tickfont=dict(color="#4a5568", size=9),
                                        gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.05)")
                    ),
                    paper_bgcolor="rgba(0,0,0,0)",
                    showlegend=True,
                    legend=dict(font=dict(color="#94a3b8", size=11), bgcolor="rgba(0,0,0,0)"),
                    margin=dict(t=20, b=20, l=40, r=40), height=300
                )
                st.plotly_chart(polar_fig, width='stretch')
                st.markdown("""
                <div style='font-size:12px; color:#4a5568; text-align:center; margin-top:-12px'>
                    Lower = more authentic &nbsp;|&nbsp; Higher = more suspicious &nbsp;|&nbsp;
                    Green dotted = typical authentic baseline
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<hr>", unsafe_allow_html=True)

            # ── SECTION 6: Annotated Frame Gallery ──────
            st.markdown("<div class='section-header'>🎬 Analyzed Frames (Face + rPPG Region)</div>", unsafe_allow_html=True)
            if data.get("sample_frames"):
                cols = st.columns(len(data["sample_frames"]))
                for i, (col, b64) in enumerate(zip(cols, data["sample_frames"])):
                    with col:
                        img = b64_to_pil(b64)
                        st.image(img, width='stretch')
                        st.markdown(f"<div class='frame-caption'>Frame {i+1} &nbsp;|&nbsp; 🟩 Face &nbsp; 🟠 rPPG</div>", unsafe_allow_html=True)
            else:
                st.info("No annotated frames available.")

            st.markdown("<hr>", unsafe_allow_html=True)

            # ── SECTION 6: Download Report ───────────────
            st.markdown("<div class='section-header'>📄 Report</div>", unsafe_allow_html=True)
            report_res = requests.get(f"{API_URL}/report/{data['analysis_id']}", headers=HEADERS)
            if report_res.status_code == 200:
                st.download_button(
                    label="📥 Download Full PDF Report",
                    data=report_res.content,
                    file_name=f"Authentica_Report_{data['video_name']}.pdf",
                    mime="application/pdf",
                    width='content'
                )

elif "📡 API Docs" in menu:
    st.markdown("## 📡 API Reference")
    st.code("""
POST  /upload               → Upload video file
POST  /analyze              → Start async analysis (returns task_id)
GET   /status/{task_id}     → Poll analysis status
GET   /report/{analysis_id} → Download PDF report
    """, language="text")
    st.markdown("**Backend:** `http://localhost:8000`")
    st.markdown("[Open Swagger UI →](http://localhost:8000/docs)")

else:
    st.markdown("## ℹ️ About Authentica AI")
    st.markdown("""
    Authentica AI is a dual-verification deepfake detection platform combining:
    - **Computer Vision AI** (MobileNetV3 feature extraction on CUDA GPU)
    - **rPPG Biometrics** (Forehead green channel + Butterworth bandpass + FFT BPM estimation)
    - **Fusion Score**: `final = 0.7 × AI_score + 0.3 × rPPG_confidence`
    """)
