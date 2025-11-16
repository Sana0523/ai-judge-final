"""
Speaker Diarization Module
Separates "who spoke when" in audio recordings
"""

import torch
import torchaudio
from pyannote.audio import Pipeline
from typing import List, Dict, Optional
import numpy as np
import os
import librosa
from dotenv import load_dotenv
from feature_extractor import get_acoustic_features
load_dotenv()

class SpeakerDiarizer:
    """
    Handles speaker diarization (identifying who spoke when)
    Uses pyannote.audio for speaker separation
    """
    
    def __init__(self, use_auth_token: Optional[str] = None):
        """
        Initialize diarization pipeline
        
        Args:
            use_auth_token: HuggingFace token for pyannote models
                           Get from: https://huggingface.co/settings/tokens
        """
        self.use_auth_token = os.getenv('HF_TOKEN')
        self.pipeline = None
        self._load_pipeline()
    
    def _load_pipeline(self):
        """Load the diarization model."""
        try:
            # Requires HuggingFace token
            if self.use_auth_token:
                self.pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=self.use_auth_token
                )
                print("✅ Diarization pipeline loaded successfully")
            else:
                print("⚠️  No HuggingFace token provided. Diarization disabled.")
                print("   Get token from: https://huggingface.co/settings/tokens")
                print("   Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")
        except Exception as e:
            print(f"❌ Failed to load diarization pipeline: {e}")
            self.pipeline = None
    
    def diarize(self, audio_path: str, num_speakers: int = 2) -> List[Dict]:
        """
        Perform speaker diarization on audio file.
        
        Args:
            audio_path: Path to audio file
            num_speakers: Expected number of speakers (for debates, usually 2)
        
        Returns:
            List of diarization segments with speaker labels and timestamps
            Example: [
                {"speaker": "SPEAKER_00", "start": 0.5, "end": 3.2},
                {"speaker": "SPEAKER_01", "start": 3.5, "end": 6.8},
                ...
            ]
        """
        if not self.pipeline:
            print("⚠️  Diarization not available. Returning single speaker.")
            return self._get_fallback_diarization(audio_path)
        
        try:
            # Run diarization
            diarization = self.pipeline(
                audio_path,
                num_speakers=num_speakers
            )
            
            # Convert to list format
            segments = []
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                segments.append({
                    "speaker": speaker,
                    "start": round(turn.start, 2),
                    "end": round(turn.end, 2),
                    "duration": round(turn.end - turn.start, 2)
                })
            
            print(f"✅ Diarization complete: Found {len(set(s['speaker'] for s in segments))} speakers")
            return segments
            
        except Exception as e:
            print(f"❌ Diarization failed: {e}")
            return self._get_fallback_diarization(audio_path)
    
    def _get_fallback_diarization(self, audio_path: str) -> List[Dict]:
        """Fallback when diarization unavailable - assume single speaker."""
        try:
            # Get audio duration
            waveform, sample_rate = torchaudio.load(audio_path)
            duration = waveform.shape[1] / sample_rate
            
            return [{
                "speaker": "SPEAKER_00",
                "start": 0.0,
                "end": round(duration, 2),
                "duration": round(duration, 2)
            }]
        except:
            return [{
                "speaker": "SPEAKER_00",
                "start": 0.0,
                "end": 0.0,
                "duration": 0.0
            }]
    
    def merge_with_transcription(
        self,
        transcription_segments: List[Dict],
        diarization_segments: List[Dict]
    ) -> List[Dict]:
        """
        Merge transcription text with speaker labels.
        
        Args:
            transcription_segments: List of {text, start, end} from Whisper
            diarization_segments: List of {speaker, start, end} from diarization
        
        Returns:
            Combined segments with speaker labels
        """
        merged = []
        
        for trans_seg in transcription_segments:
            trans_start = trans_seg["start_time"]
            trans_end = trans_seg["end_time"]
            trans_mid = (trans_start + trans_end) / 2
            
            # Find which speaker was talking at the midpoint
            speaker = "UNKNOWN"
            for diar_seg in diarization_segments:
                if diar_seg["start"] <= trans_mid <= diar_seg["end"]:
                    speaker = diar_seg["speaker"]
                    break
            
            merged.append({
                "speaker": speaker,
                "text": trans_seg["text"],
                "start_time": trans_seg["start_time"],
                "end_time": trans_seg["end_time"],
                "confidence": trans_seg.get("confidence", 0.0)
            })
        
        return merged
    
    # In diarization.py, inside the SpeakerDiarizer class

def get_speaker_statistics(self, segments: List[Dict], audio_path: str) -> Dict:
    """
    Calculate comprehensive statistics for each speaker, including:
    1. Speaking time and WPM (based on transcript segments).
    2. Pause metrics (based on time gaps between segments).
    3. Acoustic features (based on the entire audio file via librosa).
    
    Args:
        segments: List of segments with speaker labels, start_time, end_time, and text.
        audio_path: Path to the original audio file (needed for acoustic analysis).
    
    Returns:
        Statistics dictionary with all gathered metrics.
    """
    stats = {}
    
    # --- Part 1: Initial cleanup and aggregation (WPM, Speaking Time) ---
    
    # 1. Sort segments by start time
    segments.sort(key=lambda x: x["start_time"])
    
    # Initialize stats structure and aggregate basic metrics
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

    # --- Part 2: Calculate Pause Statistics ---
    for i, segment in enumerate(segments):
        if i > 0:
            previous_segment = segments[i - 1]
            pause_duration = segment["start_time"] - previous_segment["end_time"]
            
            # Attribute pause time to the speaker of the previous segment.
            if pause_duration > 0.01: # Ignore very tiny gaps
                prev_speaker = previous_segment["speaker"]
                stats[prev_speaker]["total_pause_time"] += pause_duration
                stats[prev_speaker]["num_pauses"] += 1


    # --- Part 3: Calculate final WPM and averages ---
    for speaker in stats:
        
        # WPM and Duration averages
        if stats[speaker]["num_segments"] > 0:
            stats[speaker]["avg_segment_duration"] = round(
                stats[speaker]["total_time"] / stats[speaker]["num_segments"], 2
            )
            stats[speaker]["words_per_minute"] = round(
                (stats[speaker]["words"] / stats[speaker]["total_time"]) * 60, 2
            ) if stats[speaker]["total_time"] > 0 else 0
        else:
            stats[speaker]["avg_segment_duration"] = 0.0
            stats[speaker]["words_per_minute"] = 0.0

        # Pause averages
        if stats[speaker]["num_pauses"] > 0:
            stats[speaker]["avg_pause_duration"] = round(
                stats[speaker]["total_pause_time"] / stats[speaker]["num_pauses"], 2
            )
        else:
            stats[speaker]["avg_pause_duration"] = 0.0
            
    # --- Part 4: Add Acoustic Features (Applies to whole file, but included for completeness) ---
    # NOTE: Librosa features are file-level, but are included in the stats dict for the Judge.
    acoustic_features = get_acoustic_features(audio_path)
    
    # Merge acoustic features into the stats dictionary for all speakers
    for speaker in stats:
         stats[speaker]["acoustic_features"] = acoustic_features

    return stats


# Simple implementation without pyannote (for when token not available)
class SimpleSpeakerSeparator:
    """
    Basic speaker separation using energy-based Voice Activity Detection.
    Less accurate than pyannote but doesn't require authentication.
    """
    
    def __init__(self):
        self.energy_threshold = 0.02
    
    def separate_by_channel(
        self,
        audio_path: str,
        expected_speakers: int = 2
    ) -> List[Dict]:
        """
        Separate speakers by audio channel (if stereo).
        For debates with separate microphones.
        """
        waveform, sample_rate = torchaudio.load(audio_path)
        
        segments = []
        
        if waveform.shape[0] == 2:  # Stereo
            # Speaker 1: Left channel
            # Speaker 2: Right channel
            for channel_idx in range(2):
                channel_audio = waveform[channel_idx]
                duration = channel_audio.shape[0] / sample_rate
                
                segments.append({
                    "speaker": f"SPEAKER_0{channel_idx}",
                    "start": 0.0,
                    "end": round(duration, 2),
                    "duration": round(duration, 2),
                    "channel": channel_idx
                })
        else:
            # Mono - can't separate, treat as single speaker
            duration = waveform.shape[1] / sample_rate
            segments.append({
                "speaker": "SPEAKER_00",
                "start": 0.0,
                "end": round(duration, 2),
                "duration": round(duration, 2)
            })
        
        return segments
    
    def detect_speaker_changes(
        self,
        audio_path: str,
        window_size: float = 2.0
    ) -> List[Dict]:
        """
        Detect potential speaker changes based on energy/silence.
        Very basic approach for demos.
        """
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Calculate energy in windows
        window_samples = int(window_size * sample_rate)
        energy = []
        
        for i in range(0, waveform.shape[1], window_samples):
            window = waveform[0, i:i+window_samples]
            window_energy = torch.sqrt(torch.mean(window**2)).item()
            energy.append(window_energy)
        
        # Simple speaker alternation based on energy patterns
        segments = []
        current_speaker = 0
        start_time = 0.0
        
        for i, e in enumerate(energy):
            time_pos = i * window_size
            
            # Alternate speakers at silence boundaries (very naive)
            if e < self.energy_threshold and i > 0 and energy[i-1] >= self.energy_threshold:
                segments.append({
                    "speaker": f"SPEAKER_0{current_speaker % 2}",
                    "start": start_time,
                    "end": round(time_pos, 2),
                    "duration": round(time_pos - start_time, 2)
                })
                current_speaker += 1
                start_time = time_pos
        
        # Add final segment
        total_duration = waveform.shape[1] / sample_rate
        if start_time < total_duration:
            segments.append({
                "speaker": f"SPEAKER_0{current_speaker % 2}",
                "start": start_time,
                "end": round(total_duration, 2),
                "duration": round(total_duration - start_time, 2)
            })
        
        return segments if segments else [{
            "speaker": "SPEAKER_00",
            "start": 0.0,
            "end": round(total_duration, 2),
            "duration": round(total_duration, 2)
        }]