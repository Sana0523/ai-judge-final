"""
Speaker Diarization Module (Updated for AI Judge)
"""
import torch
import torchaudio
from pyannote.audio import Pipeline
from typing import List, Dict, Optional
import numpy as np
import os
from dotenv import load_dotenv
from feature_extractor import get_acoustic_features

load_dotenv()

class SpeakerDiarizer:
    def __init__(self, use_auth_token: Optional[str] = None):
        self.use_auth_token = os.getenv('HF_TOKEN')
        self.pipeline = None
        self.pipeline_available = False
        self._load_pipeline()
    
    def _load_pipeline(self):
        try:
            if self.use_auth_token:
                # FIX: Changed 'use_auth_token' to 'token' for newer pyannote versions
                self.pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    token=self.use_auth_token 
                )
                print("✅ Diarization pipeline loaded successfully")
                self.pipeline_available = True
            else:
                print("⚠️  No HuggingFace token. Diarization disabled.")
        except Exception as e:
            print(f"❌ Failed to load diarization pipeline: {e}")
            self.pipeline = None
            self.pipeline_available = False
    
    def diarize(self, audio_path: str, num_speakers: int = 2) -> List[Dict]:
        """
        Run diarization on the audio file.
        """
        if not self.pipeline or not self.pipeline_available:
            return self._get_fallback_diarization(audio_path)
        
        try:
            # --- FIX FOR WINDOWS TORCHCODEC ISSUE ---
            # Preload audio into memory using torchaudio.load() 
            # This bypasses the internal pyannote loader that causes the warning/error.
            waveform, sample_rate = torchaudio.load(audio_path)
            
            # Pass the preloaded dictionary to the pipeline
            diarization = self.pipeline(
                {
                    "waveform": waveform, 
                    "sample_rate": sample_rate,
                    "uri": os.path.basename(audio_path)
                }, 
                num_speakers=num_speakers
            )
            
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    "speaker": speaker,
                    "start": round(turn.start, 2),
                    "end": round(turn.end, 2),
                    "duration": round(turn.end - turn.start, 2)
                })
            return segments

        except Exception as e:
            print(f"❌ Diarization failed: {e}")
            if "torchcodec" in str(e).lower():
                print("💡 TorchCodec missing or incompatible. Falling back to simple diarization.")
            self.pipeline_available = False
            return self._get_fallback_diarization(audio_path)
    
    def _get_fallback_diarization(self, audio_path: str) -> List[Dict]:
        try:
            waveform, sample_rate = torchaudio.load(audio_path)
            duration = waveform.shape[1] / sample_rate
            return [{"speaker": "SPEAKER_00", "start": 0.0, "end": round(duration, 2), "duration": round(duration, 2)}]
        except:
            return []

    def merge_with_transcription(self, transcription_segments: List[Dict], diarization_segments: List[Dict]) -> List[Dict]:
        merged = []
        for trans_seg in transcription_segments:
            trans_mid = (trans_seg["start_time"] + trans_seg["end_time"]) / 2
            speaker = "UNKNOWN"
            for diar_seg in diarization_segments:
                if diar_seg["start"] <= trans_mid <= diar_seg["end"]:
                    speaker = diar_seg["speaker"]
                    break
            
            if speaker == "UNKNOWN" and diarization_segments:
                 speaker = diarization_segments[0]["speaker"]

            merged.append({
                "speaker": speaker,
                "text": trans_seg["text"],
                "start_time": trans_seg["start_time"],
                "end_time": trans_seg["end_time"],
                "confidence": trans_seg.get("confidence", 0.0)
            })
        return merged
    
    def get_speaker_statistics(self, segments: List[Dict], audio_path: str) -> Dict:
        """
        Calculate comprehensive statistics including acoustic features.
        """
        stats = {}
        
        # 1. Basic Aggregation
        segments.sort(key=lambda x: x["start_time"])
        
        for segment in segments:
            speaker = segment["speaker"]
            duration = segment["end_time"] - segment["start_time"]
            
            if speaker not in stats:
                stats[speaker] = {
                    "total_time": 0.0,
                    "total_pause_time": 0.0,
                    "num_segments": 0,
                    "num_pauses": 0,
                    "words": 0
                }
            
            stats[speaker]["total_time"] += duration
            stats[speaker]["num_segments"] += 1
            if "text" in segment:
                stats[speaker]["words"] += len(segment["text"].split())

        # 2. Pause Calculation
        for i, segment in enumerate(segments):
            if i > 0:
                pause = segment["start_time"] - segments[i-1]["end_time"]
                if pause > 0.1:
                    prev_spk = segments[i-1]["speaker"]
                    stats[prev_spk]["total_pause_time"] += pause
                    stats[prev_spk]["num_pauses"] += 1

        # 3. Averages & WPM
        for spk in stats:
            s = stats[spk]
            if s["total_time"] > 0:
                s["words_per_minute"] = round((s["words"] / s["total_time"]) * 60, 2)
                s["avg_segment_duration"] = round(s["total_time"] / s["num_segments"], 2)
            else:
                s["words_per_minute"] = 0
                
            if s["num_pauses"] > 0:
                s["avg_pause_duration"] = round(s["total_pause_time"] / s["num_pauses"], 2)
            else:
                s["avg_pause_duration"] = 0

        # 4. ACOUSTIC FEATURES
        # Extract features for the whole file and attach to all speakers
        global_features = get_acoustic_features(audio_path)
        
        for spk in stats:
            stats[spk]["acoustic_features"] = global_features

        return stats


class SimpleSpeakerSeparator:
    """
    Lightweight fallback diarizer that splits the audio into equal segments.
    This keeps downstream components supplied with speaker labels when the
    advanced diarizer is unavailable.
    """

    def detect_speaker_changes(self, audio_path: str, num_speakers: int = 2) -> List[Dict]:
        try:
            waveform, sample_rate = torchaudio.load(audio_path)
        except Exception:
            # If audio cannot be read, return a single default speaker segment
            return [{
                "speaker": "SPEAKER_00",
                "start": 0.0,
                "end": 0.0,
                "duration": 0.0
            }]

        duration = waveform.shape[1] / sample_rate
        segment_length = duration / max(num_speakers, 1)

        segments = []
        start = 0.0
        for idx in range(num_speakers):
            end = duration if idx == num_speakers - 1 else start + segment_length
            segments.append({
                "speaker": f"SPEAKER_{idx:02d}",
                "start": round(start, 2),
                "end": round(end, 2),
                "duration": round(end - start, 2)
            })
            start = end

        return segments