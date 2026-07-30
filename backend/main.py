import sys
import os
import logging

# Ensure the project root is always on the path regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Depends, Security
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session
import shutil
import uuid
from typing import Dict

# Import local modules
from utils.video_utils import processor
from models.rppg_estimator import rppg_estimator
from models.deepfake_detector import detector
from utils.report_generator import report_generator
from backend import database, models_db

# Configure structured logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Initialize database
models_db.Base.metadata.create_all(bind=database.engine)

app = FastAPI(title="Authentica AI Backend")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Security configuration
API_KEY = os.environ.get("AUTHENTICA_API_KEY", "gs_secret_key_2024")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)

def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        logger.warning("Failed authentication attempt")
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return api_key

@app.post("/upload")
async def upload_video(file: UploadFile = File(...), api_key: str = Security(verify_api_key)):
    logger.info(f"Received upload request for file: {file.filename}")
    
    # Validation: Mime Type
    if file.content_type not in ["video/mp4", "video/avi", "video/x-msvideo", "application/octet-stream"]:
        logger.warning(f"Upload failed: Invalid file type ({file.content_type})")
        raise HTTPException(status_code=400, detail="Invalid file type. Only MP4 and AVI are supported.")
        
    # Validation: File Size (max 50MB)
    file.file.seek(0, os.SEEK_END)
    file_size = file.file.tell()
    file.file.seek(0)
    if file_size > 50 * 1024 * 1024:
        logger.warning(f"Upload failed: File too large ({file_size} bytes)")
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 50MB.")

    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    logger.info(f"File successfully uploaded: {file_id}")
    return {"file_id": file_id, "file_path": file_path, "filename": file.filename}

@app.post("/analyze")
async def analyze_video(data: Dict, background_tasks: BackgroundTasks, db: Session = Depends(database.get_db), api_key: str = Security(verify_api_key)):
    file_path = data.get("file_path")
    if not file_path or not os.path.exists(file_path):
        logger.error(f"Analyze failed: Video file not found ({file_path})")
        raise HTTPException(status_code=404, detail="Video file not found")

    task_id = str(uuid.uuid4())
    logger.info(f"Starting analysis task: {task_id}")
    
    # Create initial DB entry
    db_result = models_db.AnalysisResult(
        id=task_id,
        video_name=str(os.path.basename(file_path)),
        status="processing"
    )
    db.add(db_result)
    db.commit()

    # Pass a new session to the background task to avoid threading issues
    background_tasks.add_task(process_video_task, task_id, file_path, database.SessionLocal())
    
    return {"analysis_id": task_id, "status": "processing"}

def process_video_task(task_id: str, file_path: str, db: Session):
    import cv2
    import base64
    import numpy as np
    import torch

    try:
        logger.info(f"Task {task_id}: Extracting frames")
        # 1. Extract Frames
        frames = processor.extract_frames(file_path, sample_rate=10)
        if not frames:
            raise Exception("Could not extract frames")

        # 2. Process Frames for Face and Biometrics
        logger.info(f"Task {task_id}: Processing frames for face and biometrics")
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
            raise Exception("No face detected in video")

        # 3. Extract rPPG signal BEFORE BPM estimation (for waveform display)
        green_signal = []
        for fh_frame in forehead_frames:
            if fh_frame.size > 0:
                green_signal.append(float(np.mean(fh_frame[:, :, 1])))

        # 4. Model Inference
        logger.info(f"Task {task_id}: Running deepfake and rPPG models")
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

        logger.info(f"Task {task_id}: Analysis completed. Updating database.")
        db_result = db.query(models_db.AnalysisResult).filter(models_db.AnalysisResult.id == task_id).first()
        if db_result:
            db_result.status = "completed"
            db_result.deepfake_score = float(round(deepfake_score, 1))
            db_result.bpm = float(rppg_result["bpm"])
            db_result.rppg_confidence = float(rppg_confidence)
            db_result.is_valid_pulse = bool(rppg_result["is_valid_pulse"])
            db_result.final_score = float(round(final_score, 1))
            db_result.risk_level = str(risk)
            db_result.total_frames = int(len(frames))
            db_result.face_detected_frames = int(len(face_frames))
            db_result.processing_device = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
            db_result.gpu_name = str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "N/A"
            db_result.sample_frames = sample_frames_b64
            db_result.rppg_signal = norm_signal[:60]
            db_result.signal_breakdown = {
                "frequency":  float(signal_breakdown.get("frequency_score", 0.5)),
                "texture":    float(signal_breakdown.get("texture_score", 0.5)),
                "temporal":   float(signal_breakdown.get("temporal_score", 0.5)),
                "color":      float(signal_breakdown.get("color_score", 0.5)),
                "deep_features": float(signal_breakdown.get("deep_score", 0.5)),
            }
            db.commit()

    except Exception as e:
        logger.error(f"Task {task_id}: Failed with error: {str(e)}")
        db_result = db.query(models_db.AnalysisResult).filter(models_db.AnalysisResult.id == task_id).first()
        if db_result:
            db_result.status = "failed"
            db_result.error_message = str(e)
            db.commit()
    finally:
        db.close()

@app.get("/status/{analysis_id}")
async def get_status(analysis_id: str, db: Session = Depends(database.get_db), api_key: str = Security(verify_api_key)):
    result = db.query(models_db.AnalysisResult).filter(models_db.AnalysisResult.id == analysis_id).first()
    if not result:
        raise HTTPException(status_code=404, detail="Analysis results not found")
    
    if result.status != "completed":
        return {"status": result.status, "analysis_id": analysis_id, "error": result.error_message}
    
    return {
        "status": result.status,
        "analysis_id": result.id,
        "video_name": result.video_name,
        "deepfake_score": result.deepfake_score,
        "bpm": result.bpm,
        "rppg_confidence": result.rppg_confidence,
        "is_valid_pulse": result.is_valid_pulse,
        "final_score": result.final_score,
        "risk_level": result.risk_level,
        "total_frames": result.total_frames,
        "face_detected_frames": result.face_detected_frames,
        "processing_device": result.processing_device,
        "gpu_name": result.gpu_name,
        "sample_frames": result.sample_frames,
        "rppg_signal": result.rppg_signal,
        "signal_breakdown": result.signal_breakdown
    }

@app.get("/report/{analysis_id}")
async def get_report(analysis_id: str, db: Session = Depends(database.get_db), api_key: str = Security(verify_api_key)):
    result = db.query(models_db.AnalysisResult).filter(models_db.AnalysisResult.id == analysis_id).first()
    if not result or result.status != "completed":
        raise HTTPException(status_code=404, detail="Analysis results not found or incomplete")
    
    data = {
        "analysis_id": result.id,
        "video_name": result.video_name,
        "deepfake_score": result.deepfake_score,
        "bpm": result.bpm,
        "rppg_confidence": result.rppg_confidence,
        "is_valid_pulse": result.is_valid_pulse,
        "final_score": result.final_score,
        "risk_level": result.risk_level,
        "total_frames": result.total_frames,
        "face_detected_frames": result.face_detected_frames,
        "processing_device": result.processing_device,
        "gpu_name": result.gpu_name,
        "signal_breakdown": result.signal_breakdown
    }
    
    report_filename = f"report_{analysis_id}.pdf"
    report_path = os.path.join(UPLOAD_DIR, report_filename)
    
    report_generator.generate_report(data, report_path)
    
    return FileResponse(report_path, media_type="application/pdf", filename=f"Authentica_Report_{data['video_name']}.pdf")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
