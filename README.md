# 🛡️ Authentica AI — Deepfake & Biometric Verification Platform

> A production-grade deepfake detection system that fuses **Computer Vision AI** with **rPPG biometric signals** to verify video authenticity. Built with an enterprise architecture featuring async processing, persistent storage, API authentication, and Docker containerization.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **Dual Verification** | Combines deepfake probability scoring with heart rate (BPM) validation via a weighted fusion algorithm (`70% AI + 30% Biometric`) |
| **rPPG Biometrics** | Extracts pulse signals from the forehead ROI using FFT analysis and Butterworth bandpass filtering |
| **GPU Accelerated** | CUDA-optimized (RTX 2050) PyTorch inference with MobileNetV3 feature extraction |
| **Async Processing** | Non-blocking video analysis via FastAPI `BackgroundTasks` with real-time status polling |
| **Persistent Storage** | SQLite database (SQLAlchemy ORM) for durable analysis results across server restarts |
| **API Authentication** | Secured endpoints with API Key header authentication (`X-API-Key`) |
| **Input Validation** | Server-side MIME type checking and 50 MB file size enforcement |
| **Containerized** | Full Docker Compose stack for one-command deployment |
| **PDF Reporting** | Automated generation of detailed technical analysis reports |
| **Ensemble Breakdown** | 5-signal analysis (Frequency, Texture, Temporal, Color, Deep Features) with polar visualization |

---

## 🏗️ Architecture

```
┌──────────────┐       HTTP + API Key       ┌──────────────────────────┐
│   Streamlit  │ ◄─────────────────────────► │   FastAPI Backend        │
│   Frontend   │   POST /upload             │                          │
│  (Port 8501) │   POST /analyze            │  ┌────────────────────┐  │
│              │   GET  /status/{id}        │  │  BackgroundTasks   │  │
│              │   GET  /report/{id}        │  │  (Video Pipeline)  │  │
└──────────────┘                            │  └────────┬───────────┘  │
                                            │           │              │
                                            │  ┌────────▼───────────┐  │
                                            │  │  SQLite + ORM      │  │
                                            │  │  (SQLAlchemy)      │  │
                                            │  └────────────────────┘  │
                                            └──────────────────────────┘
```

### Analysis Pipeline

1. **Frame Extraction** — OpenCV samples frames from the uploaded video
2. **Face Detection** — MediaPipe isolates face ROI and forehead region
3. **Deepfake Inference** — MobileNetV3 ensemble on CUDA GPU
4. **rPPG Estimation** — Green channel FFT + Butterworth bandpass → BPM
5. **Score Fusion** — `final = 0.7 × AI_score + 0.3 × rPPG_confidence`

---

## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| **Backend** | FastAPI, Uvicorn, SQLAlchemy, SQLite |
| **Frontend** | Streamlit, Plotly, Pandas |
| **ML / CV** | PyTorch, OpenCV, MediaPipe, SciPy |
| **Security** | API Key Authentication, Input Validation |
| **DevOps** | Docker, Docker Compose |
| **Testing** | Pytest, FastAPI TestClient |
| **Report** | FPDF2 |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (optional, falls back to CPU)
- Docker & Docker Compose (for containerized deployment)

### Option A: Docker (Recommended)

Spin up the entire stack with a single command:

```bash
docker-compose up --build
```

| Service | URL |
|---|---|
| Frontend (Dashboard) | `http://localhost:8501` |
| Backend (API) | `http://localhost:8000` |
| Swagger Docs | `http://localhost:8000/docs` |

### Option B: Local Development

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the backend** (Terminal 1):
   ```bash
   python backend/main.py
   ```
   *Runs on `http://localhost:8000`*

3. **Start the frontend** (Terminal 2):
   ```bash
   streamlit run frontend/app.py
   ```
   *Opens at `http://localhost:8501`*

---

## 📂 Project Structure

```
Authentica/
├── backend/
│   ├── main.py              # FastAPI app, routes, auth, background tasks
│   ├── database.py          # SQLAlchemy engine & session setup
│   └── models_db.py         # ORM models (AnalysisResult)
├── frontend/
│   └── app.py               # Streamlit dashboard with async status polling
├── models/
│   ├── deepfake_detector.py  # MobileNetV3 ensemble deepfake classifier
│   └── rppg_estimator.py     # FFT-based rPPG heart rate estimator
├── utils/
│   ├── video_utils.py        # Frame extraction & face ROI detection
│   └── report_generator.py   # PDF report generation
├── tests/
│   └── test_main.py          # Pytest unit & integration tests
├── Dockerfile.backend        # Backend container image
├── Dockerfile.frontend       # Frontend container image
├── docker-compose.yml        # Multi-container orchestration
├── requirements.txt          # Python dependencies
└── uploads/                  # Runtime storage for videos & reports
```

---

## 🔒 API Reference

All endpoints require the `X-API-Key` header. Default key: `gs_secret_key_2024` (configurable via `AUTHENTICA_API_KEY` environment variable).

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/upload` | Upload a video file (MP4/AVI, max 50 MB) |
| `POST` | `/analyze` | Start async analysis → returns `{ analysis_id, status }` |
| `GET` | `/status/{id}` | Poll task status (`processing` / `completed` / `failed`) |
| `GET` | `/report/{id}` | Download the generated PDF report |

### Example

```bash
# Upload a video
curl -X POST http://localhost:8000/upload \
  -H "X-API-Key: gs_secret_key_2024" \
  -F "file=@sample_video.mp4"

# Start analysis
curl -X POST http://localhost:8000/analyze \
  -H "X-API-Key: gs_secret_key_2024" \
  -H "Content-Type: application/json" \
  -d '{"file_path": "uploads/<file_id>_sample_video.mp4"}'

# Poll status
curl http://localhost:8000/status/<analysis_id> \
  -H "X-API-Key: gs_secret_key_2024"
```

---

## 🧪 Testing

Run the automated test suite:

```bash
pytest tests/ -v
```

Tests cover:
- ✅ Authentication enforcement (missing key, invalid key)
- ✅ Input validation (invalid file types rejected)
- ✅ Endpoint availability (404 for missing resources)
- ✅ Async task lifecycle

---

## 📊 Usage

1. Open the dashboard at `http://localhost:8501`
2. Upload a video file (`.mp4` or `.avi`)
3. Click **🚀 Run Analysis** — the system processes asynchronously
4. View the **Authenticity Score**, **BPM**, **rPPG Confidence**, and **Ensemble Signal Breakdown**
5. Download the **PDF Report** for a detailed technical breakdown

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AUTHENTICA_API_KEY` | `gs_secret_key_2024` | API key for backend authentication |
| `API_URL` | `http://localhost:8000` | Backend URL (used by frontend in Docker) |

---

## 📄 License

This project is for educational and demonstration purposes.
