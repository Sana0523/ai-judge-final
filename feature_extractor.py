import librosa
import numpy as np
from typing import Dict
def get_acoustic_features(audio_path: str) -> Dict:
"""
    Extracts acoustic features (Pitch, Volume, etc.) from an audio file 
    for use by the AI Judge in scoring "Delivery".
    
    Args:
        audio_path: Path to the temporary audio file.
        
    Returns:
        A dictionary of key acoustic metrics.
    """
    try:
      y,sr=librosa.load(audio_path,sr=None)
      f0, voiced_flag, voiced_probs= librosa.pyin(
        y,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C5'),
        sr=sr
      )
      f0_voiced= f0[voiced_flag]
      f0_voiced = f0_voiced[np.nonzero(f0_voiced)]

      frame_length = 2048
      hop_length = 512
      rms= librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
      # Pitch Metrics
      mean_pitch = float(np.mean(f0_voiced)) if f0_voiced.size > 0 else 0.0
      pitch_std = float(np.std(f0_voiced)) if f0_voiced.size > 0 else 0.0
      mean_volume=float(np.mean(rms))
      volume_std=float(np.std(rms))

      total_frames=len(f0)
      voiced_frames=np.sum(voiced_flag)
      voicing_rate=(voiced_frames/total_frames) if total_frames > 0 else 0.0
  
      return {
            "mean_pitch_hz": round(mean_pitch, 2),
            "pitch_variability_hz": round(pitch_std, 2),
            "mean_volume_rms": round(mean_volume, 4),
            "volume_variability_rms": round(volume_std, 4),
            "voicing_rate_percent": round(voicing_rate * 100, 2),
            "total_audio_duration_s": round(len(y) / sr, 2)
      }
    except Exception as e:
      print(f"Error extracting librosa acoustic features: {e}")
      return {}