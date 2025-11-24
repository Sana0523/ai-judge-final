import librosa
import numpy as np
from typing import Dict

def get_acoustic_features(audio_path: str) -> Dict:
    """
    Extracts acoustic features (Pitch, Volume, etc.) from an audio file 
    for use by the AI Judge in scoring "Delivery".
    """
    try:
        # 1. Load the audio file
        # sr=None preserves the native sampling rate
        y, sr = librosa.load(audio_path, sr=None) 

        # 2. Extract Pitch (Fundamental Frequency - F0) using pyin
        # We use a range typical for human speech (C2 to C5)
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, 
            fmin=librosa.note_to_hz('C2'), 
            fmax=librosa.note_to_hz('C5'), 
            sr=sr
        )
        
        # Filter out unvoiced frames (silence/unvoiced speech)
        f0_voiced = f0[voiced_flag]
        # Ensure we don't have any remaining NaNs or zeros
        f0_voiced = f0_voiced[~np.isnan(f0_voiced)]

        # 3. Extract Energy (Root Mean Square - RMS)
        rms = librosa.feature.rms(y=y)[0]

        # 4. Calculate Metrics
        mean_pitch = float(np.mean(f0_voiced)) if f0_voiced.size > 0 else 0.0
        pitch_std = float(np.std(f0_voiced)) if f0_voiced.size > 0 else 0.0
        
        mean_volume = float(np.mean(rms))
        volume_std = float(np.std(rms))
        
        # Calculate voicing rate (percentage of time spent speaking)
        total_frames = len(f0)
        voiced_frames = np.sum(voiced_flag)
        voicing_rate = (voiced_frames / total_frames) * 100 if total_frames > 0 else 0.0
        
        return {
            "mean_pitch_hz": round(mean_pitch, 2),
            "pitch_variability_hz": round(pitch_std, 2),
            "mean_volume_rms": round(mean_volume, 4),
            "volume_variability_rms": round(volume_std, 4),
            "voicing_rate_percent": round(voicing_rate, 2),
            "total_duration_s": round(len(y) / sr, 2)
        }

    except Exception as e:
        print(f"❌ Librosa Feature Extraction failed: {e}")
        # Return a safe default dictionary so the pipeline doesn't crash
        return {
            "mean_pitch_hz": 0.0,
            "pitch_variability_hz": 0.0,
            "mean_volume_rms": 0.0,
            "volume_variability_rms": 0.0,
            "voicing_rate_percent": 0.0,
            "total_duration_s": 0.0
        }