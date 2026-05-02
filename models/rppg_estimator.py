import numpy as np
from scipy.signal import butter, filtfilt
from typing import List, Dict

class RPPEstimator:
    def __init__(self, fps: float = 30.0):
        self.fps = fps
        self.min_hz = 0.7  # ~42 BPM
        self.max_hz = 4.0  # ~240 BPM

    def _butter_bandpass(self, lowcut, highcut, fs, order=5):
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return b, a

    def _apply_bandpass_filter(self, data: np.ndarray) -> np.ndarray:
        b, a = self._butter_bandpass(self.min_hz, self.max_hz, self.fps, order=4)
        return filtfilt(b, a, data)

    def estimate_bpm(self, forehead_frames: List[np.ndarray]) -> Dict:
        """
        Processes a sequence of forehead crops to estimate heart rate (BPM).
        """
        if len(forehead_frames) < self.fps * 2:  # Need at least 2 seconds
            return {"bpm": 0, "confidence": 0, "status": "Insufficient data"}

        # 1. Extract green channel mean for each frame
        green_signals = []
        for frame in forehead_frames:
            if frame.size == 0:
                continue
            # Green channel is index 1 in BGR
            green_mean = np.mean(frame[:, :, 1])
            green_signals.append(green_mean)

        if not green_signals:
            return {"bpm": 0, "confidence": 0, "status": "No valid signals"}

        signal = np.array(green_signals)
        
        # 2. Detrend
        signal = signal - np.mean(signal)
        
        # 3. Apply Bandpass Filter
        try:
            filtered_signal = self._apply_bandpass_filter(signal)
        except Exception as e:
            return {"bpm": 0, "confidence": 0, "status": f"Filter error: {str(e)}"}

        # 4. Perform FFT
        n = len(filtered_signal)
        freqs = np.fft.fftfreq(n, d=1/self.fps)
        fft_vals = np.abs(np.fft.fft(filtered_signal))
        
        # Only keep positive frequencies within human range
        mask = (freqs >= self.min_hz) & (freqs <= self.max_hz)
        target_freqs = freqs[mask]
        target_fft = fft_vals[mask]
        
        if len(target_fft) == 0:
            return {"bpm": 0, "confidence": 0, "status": "No signal in range"}

        # 5. Peak Finding
        idx = np.argmax(target_fft)
        best_freq = target_freqs[idx]
        bpm = best_freq * 60
        
        # 6. Confidence (Relative strength of the peak)
        total_energy = np.sum(target_fft)
        peak_energy = target_fft[idx]
        confidence = (peak_energy / total_energy) * 100 if total_energy > 0 else 0
        
        # Validate BPM Range (50-120 as per requirement)
        # Explicitly cast to native Python bool to avoid numpy.bool_ serialization errors
        is_valid = bool(50 <= bpm <= 120)
        
        return {
            "bpm": round(float(bpm), 1),
            "confidence": round(float(confidence), 1),
            "is_valid_pulse": is_valid,
            "status": "Success" if is_valid else "Out of range"
        }

rppg_estimator = RPPEstimator()
