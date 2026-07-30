from sqlalchemy import Column, String, Float, Boolean, Integer, JSON, DateTime
from .database import Base
from datetime import datetime

class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id = Column(String, primary_key=True, index=True)
    video_name = Column(String, index=True)
    status = Column(String, default="processing")  # processing, completed, failed
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Results
    deepfake_score = Column(Float, nullable=True)
    bpm = Column(Float, nullable=True)
    rppg_confidence = Column(Float, nullable=True)
    is_valid_pulse = Column(Boolean, nullable=True)
    final_score = Column(Float, nullable=True)
    risk_level = Column(String, nullable=True)
    
    # Extended metrics stored as JSON to avoid complex relational models for a simple app
    total_frames = Column(Integer, nullable=True)
    face_detected_frames = Column(Integer, nullable=True)
    processing_device = Column(String, nullable=True)
    gpu_name = Column(String, nullable=True)
    
    # We can store signal breakdown and base64 frames as JSON strings
    sample_frames = Column(JSON, nullable=True)
    rppg_signal = Column(JSON, nullable=True)
    signal_breakdown = Column(JSON, nullable=True)
    error_message = Column(String, nullable=True)
