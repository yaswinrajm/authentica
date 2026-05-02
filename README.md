# Authentica AI - Deepfake & Biometric Verification Platform

Authentica AI is a production-style MVP that detects deepfake videos by combining traditional Computer Vision features (AI) with physical biometric signals (rPPG).

## Key Features
- **Dual Verification:** Combines Deepfake probability with heart rate (BPM) validation.
- **Biometric Module (rPPG):** Extracts pulse signals from the forehead ROI using FFT and bandpass filtering.
- **GPU Accelerated:** Uses CUDA (RTX 2050 optimized) for PyTorch feature extraction.
- **PDF Reporting:** Automated generation of technical analysis reports.
- **Async Backend:** Built with FastAPI for high-performance processing.

## Tech Stack
- **Backend:** FastAPI, Uvicorn
- **Frontend:** Streamlit, Plotly
- **ML/CV:** PyTorch, OpenCV, MediaPipe, SciPy
- **Report:** FPDF2

## Installation

1. **Clone the repository** (or navigate to the folder).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

You will need two terminals:

### Terminal 1: Backend (FastAPI)
```bash
python backend/main.py
```
*The backend will run on `http://localhost:8000`*

### Terminal 2: Frontend (Streamlit)
```bash
streamlit run frontend/app.py
```
*The dashboard will open in your browser at `http://localhost:8501`*

## Project Structure
- `/backend`: FastAPI application and endpoints.
- `/frontend`: Streamlit dashboard code.
- `/models`: rPPG logic and PyTorch deepfake detection modules.
- `/utils`: Video processing, face detection, and report generation utilities.
- `/uploads`: Temporary storage for uploaded videos and generated reports.

## Usage
1. Upload a video file (.mp4 or .avi).
2. Click **Run Analysis**.
3. View the Authenticity Score and Biometric metrics.
4. Download the PDF report for a detailed breakdown.
