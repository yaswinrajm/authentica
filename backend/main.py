import sys
import os

# Ensure the project root is always on the path regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
import shutil
import uuid
from typing import Dict

# Import local modules
from utils.video_utils import processor
from models.rppg_estimator import rppg_estimator
from models.deepfake_detector import detector
from utils.report_generator import report_generator

app = FastAPI(title="Authentica AI Backend")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# In-memory storage for analysis results (for MVP demo)
analysis_results = {}

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    return {"file_id": file_id, "file_path": file_path, "filename": file.filename}

@app.post("/analyze")
async def analyze_video(data: Dict):
    import cv2
    import base64
    import numpy as np
    import torch

    file_path = data.get("file_path")
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Video file not found")

    # 1. Extract Frames
    frames = processor.extract_frames(file_path, sample_rate=10)
    if not frames:
        raise HTTPException(status_code=400, detail="Could not extract frames")

    # 2. Process Frames for Face and Biometrics
    face_frames = []
    forehead_frames = []
    annotated_frames = []   # Frames with drawn bounding boxes
    bboxes = []

    for frame in frames:
        res = processor.get_face_roi(frame)
        if res:
            face_crop, bbox, forehead_crop = res
            face_frames.append(face_crop)
            forehead_frames.append(forehead_crop)
            bboxes.append(bbox)

            # Draw bounding box on original frame
            annotated = frame.copy()
            x, y, w, h = bbox
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 128), 2)
            # Draw forehead indicator
            fh_x = x + w // 2
            fh_y = y
            fh_size = max(10, int(h * 0.15))
            cv2.rectangle(annotated,
                          (fh_x - fh_size, fh_y - fh_size),
                          (fh_x + fh_size, fh_y + fh_size),
                          (255, 165, 0), 2)
            cv2.putText(annotated, "rPPG ROI", (fh_x - fh_size, fh_y - fh_size - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)
            cv2.putText(annotated, "Face", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 128), 1)
            annotated_frames.append(annotated)

    if not face_frames:
        raise HTTPException(status_code=400, detail="No face detected in video")

    # 3. Extract rPPG signal BEFORE BPM estimation (for waveform display)
    green_signal = []
    for fh_frame in forehead_frames:
        if fh_frame.size > 0:
            green_signal.append(float(np.mean(fh_frame[:, :, 1])))

    # 4. Model Inference
    deepfake_prob = detector.predict(face_frames)
    rppg_result = rppg_estimator.estimate_bpm(forehead_frames)

    # 5. Fusion Logic
    deepfake_score = (1 - deepfake_prob) * 100
    rppg_confidence = rppg_result["confidence"]
    final_score = (0.7 * deepfake_score) + (0.3 * rppg_confidence)

    # 6. Risk Level
    if final_score > 75:
        risk = "Low"
    elif final_score > 40:
        risk = "Medium"
    else:
        risk = "High"

    # 7. Encode sample annotated frames as base64 for UI display (up to 4)
    sample_frames_b64 = []
    step = max(1, len(annotated_frames) // 4)
    for i in range(0, min(len(annotated_frames), 4 * step), step):
        frame = annotated_frames[i]
        frame_resized = cv2.resize(frame, (320, 240))
        _, buffer = cv2.imencode(".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buffer).decode("utf-8")
        sample_frames_b64.append(b64)

    # 8. Normalize green signal for waveform (mean-centered)
    if green_signal:
        mean_g = float(np.mean(green_signal))
        norm_signal = [round(float(v) - mean_g, 3) for v in green_signal]
    else:
        norm_signal = []

    # Capture per-signal breakdown from ensemble detector
    signal_breakdown = getattr(detector, "last_signals", {})

    result = {
        "analysis_id": str(uuid.uuid4()),
        "video_name": str(os.path.basename(file_path)),
        "deepfake_score": float(round(deepfake_score, 1)),
        "bpm": float(rppg_result["bpm"]),
        "rppg_confidence": float(rppg_confidence),
        "is_valid_pulse": bool(rppg_result["is_valid_pulse"]),
        "final_score": float(round(final_score, 1)),
        "risk_level": str(risk),
        # Enhanced data for dashboard
        "total_frames": int(len(frames)),
        "face_detected_frames": int(len(face_frames)),
        "processing_device": "CUDA (GPU)" if torch.cuda.is_available() else "CPU",
        "gpu_name": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "N/A",
        "sample_frames": sample_frames_b64,
        "rppg_signal": norm_signal[:60],
        # Per-signal ensemble breakdown
        "signal_breakdown": {
            "frequency":  float(signal_breakdown.get("frequency_score", 0.5)),
            "texture":    float(signal_breakdown.get("texture_score", 0.5)),
            "temporal":   float(signal_breakdown.get("temporal_score", 0.5)),
            "color":      float(signal_breakdown.get("color_score", 0.5)),
            "deep_features": float(signal_breakdown.get("deep_score", 0.5)),
        }
    }

    analysis_results[result["analysis_id"]] = result
    return result

@app.get("/report/{analysis_id}")
async def get_report(analysis_id: str):
    if analysis_id not in analysis_results:
        raise HTTPException(status_code=404, detail="Analysis results not found")
    
    data = analysis_results[analysis_id]
    report_filename = f"report_{analysis_id}.pdf"
    report_path = os.path.join(UPLOAD_DIR, report_filename)
    
    report_generator.generate_report(data, report_path)
    
    return FileResponse(report_path, media_type="application/pdf", filename=f"Authentica_Report_{data['video_name']}.pdf")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
