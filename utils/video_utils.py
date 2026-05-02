import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Optional
import urllib.request
import os

# ---- MediaPipe Task-based Face Landmarker (v0.10.x API) ----
def _ensure_model(model_path: str, url: str):
    if not os.path.exists(model_path):
        print(f"Downloading MediaPipe model to {model_path} ...")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        urllib.request.urlretrieve(url, model_path)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

class VideoProcessor:
    def __init__(self):
        self._init_face_mesh()

    def _init_face_mesh(self):
        """Initialize MediaPipe Face Landmarker using the new Tasks API."""
        try:
            _ensure_model(MODEL_PATH, MODEL_URL)
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self.use_tasks_api = True
            print("MediaPipe Tasks API initialized.")
        except Exception as e:
            print(f"MediaPipe Tasks API failed ({e}). Falling back to Haar Cascade.")
            self.face_landmarker = None
            self.use_tasks_api = False
            # Fallback: OpenCV Haar Cascade
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def extract_frames(self, video_path: str, sample_rate: int = 5) -> List[np.ndarray]:
        """Extracts frames from a video file at a given sample rate."""
        cap = cv2.VideoCapture(video_path)
        frames = []
        count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if count % sample_rate == 0:
                frames.append(frame)
            count += 1
        cap.release()
        return frames

    def get_face_roi(self, frame: np.ndarray) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]]:
        """
        Detects face and returns: (face_crop, (x, y, w, h), forehead_crop)
        """
        h, w, _ = frame.shape

        if self.use_tasks_api:
            return self._get_roi_tasks(frame, h, w)
        else:
            return self._get_roi_haar(frame, h, w)

    def _get_roi_tasks(self, frame, h, w):
        from mediapipe.tasks.python import vision as mp_vision
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.face_landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]

        x_coords = [lm.x * w for lm in landmarks]
        y_coords = [lm.y * h for lm in landmarks]
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        x_min, y_min = max(0, x_min), max(0, y_min)
        x_max, y_max = min(w, x_max), min(h, y_max)

        face_crop = frame[y_min:y_max, x_min:x_max]

        # Forehead: landmark 10 is the top-center of the forehead
        fh_x = int(landmarks[10].x * w)
        fh_y = int(landmarks[10].y * h)
        fh_size = max(10, int((y_max - y_min) * 0.15))

        forehead_crop = frame[
            max(0, fh_y - fh_size): min(h, fh_y + fh_size),
            max(0, fh_x - fh_size): min(w, fh_x + fh_size)
        ]
        return face_crop, (x_min, y_min, x_max - x_min, y_max - y_min), forehead_crop

    def _get_roi_haar(self, frame, h, w):
        """Fallback using Haar Cascade for face detection."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            return None
        x, y, fw, fh = faces[0]
        face_crop = frame[y:y+fh, x:x+fw]
        # Approximate forehead as top 20% of face bounding box
        fh_h = int(fh * 0.20)
        forehead_crop = frame[y:y+fh_h, x:x+fw]
        return face_crop, (x, y, fw, fh), forehead_crop

processor = VideoProcessor()
