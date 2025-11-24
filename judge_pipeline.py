import json
import google.generativeai as genai
from typing import Dict, List
import os
from dotenv import load_dotenv

load_dotenv()

# --- Configuration ---
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("⚠️ WARNING: GEMINI_API_KEY not found in environment variables.")

genai.configure(api_key=api_key)

# Configuration for generation
generation_config = {
  "temperature": 0.4,
  "top_p": 1,
  "top_k": 32,
  "max_output_tokens": 2048,
  "response_mime_type": "application/json",
}

# --- Model Selection Logic ---
def get_best_model_name():
    """Dynamically selects the best available Gemini model."""
    print("🔍 Auto-detecting available Gemini models...")
    try:
        # List all models that support content generation
        available_models = [
            m.name for m in genai.list_models() 
            if 'generateContent' in m.supported_generation_methods
        ]
        
        print(f"📋 Available Models: {available_models}")
        
        # Priority list: prefer latest Flash/Lite models first, fallback to Pro
        # Note: Model names from API usually start with 'models/'
        priority_list = [
            "models/gemini-2.5-flash",
            "models/gemini-2.5-flash-lite",
            "models/gemini-2.0-flash",
            "models/gemini-2.0-flash-lite",
            "models/gemini-1.5-flash",
            "models/gemini-1.5-pro",
            "models/gemini-pro",
            "models/gemini-1.0-pro"
        ]
        
        for target in priority_list:
            if target in available_models:
                print(f"✅ Selected Model: {target}")
                return target.replace("models/", "") # Library often wants just the name, but some versions accept full path. 
                                                     # Let's strip prefix to be safe as genai.GenerativeModel handles it.
        
        # Fallback: Use the first available one
        if available_models:
            fallback = available_models[0].replace("models/", "")
            print(f"⚠️ No priority model found. Using fallback: {fallback}")
            return fallback
            
    except Exception as e:
        print(f"⚠️ Model listing failed: {e}")
    
    print("⚠️ Using default fallback 'gemini-pro'")
    return "gemini-pro"

# Select the model once at startup, allow env override for debugging
JUDGE_MODEL_NAME = os.getenv("GEMINI_MODEL_OVERRIDE") or get_best_model_name()

# --- Constants ---

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "object",
            "description": "Scoring results for each speaker.",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "Logic_Coherence": {"type": "integer", "description": "1-10 score on argument structure."},
                    "Evidence_Facts": {"type": "integer", "description": "1-10 score on data/facts usage."},
                    "Delivery_Clarity": {"type": "integer", "description": "1-10 score on pace, tone, volume."},
                    "Total_Score": {"type": "integer", "description": "Sum of the three scores."}
                },
                "required": ["Logic_Coherence", "Evidence_Facts", "Delivery_Clarity", "Total_Score"]
            }
        },
        "overall_winner": {"type": "string", "description": "The winning speaker ID."},
        "feedback_summary": {
            "type": "object",
            "description": "Constructive feedback per speaker.",
            "additionalProperties": {"type": "string"}
        }
    },
    "required": ["scores", "overall_winner", "feedback_summary"]
}

SYSTEM_PROMPT = """
You are an AI Debate Judge. Analyze the transcript and statistics to score speakers (1-10) on Logic, Evidence, and Delivery.

DATA EXPLANATION:
- WPM (Words Per Minute): Ideal is 130-160. Too fast >190, too slow <100.
- Pitch Variability: Higher values indicate dynamic intonation (good). Low values (<20Hz) indicate monotone.
- Voicing Rate: % of time spent speaking vs silence.

SCORING CRITERIA:
1. Logic: Do arguments follow a clear premise-conclusion structure?
2. Evidence: Are specific facts or examples cited?
3. Delivery: Use WPM, Pitch, and Pauses. Penalize monotone or excessive hesitation.

OUTPUT:
Return ONLY a JSON object matching the schema provided.
"""

class JudgePipeline:
    def __init__(self):
        self.model_name = JUDGE_MODEL_NAME
        try:
            print(f"🚀 Initializing Judge with model: {JUDGE_MODEL_NAME}")
            self.model = genai.GenerativeModel(
                model_name=JUDGE_MODEL_NAME,
                generation_config=generation_config,
                system_instruction=SYSTEM_PROMPT
            )
            print(f"✅ Judge Pipeline initialized successfully")
        except Exception as e:
            print(f"❌ Failed to init Judge Pipeline: {e}")
            self.model = None

    def format_debate_data(self, transcript: List[Dict], stats: Dict) -> str:
        """Compiles data into a prompt string."""
        
        # 1. Statistics Section
        prompt = "--- SPEAKER STATISTICS ---\n"
        for speaker, data in stats.items():
            prompt += f"\nSPEAKER: {speaker}\n"
            # Speaking stats
            prompt += f"  Total Speaking Time: {data.get('total_time', 0):.2f}s\n"
            prompt += f"  Words Per Minute: {data.get('words_per_minute', 0)}\n"
            prompt += f"  Avg Pause Duration: {data.get('avg_pause_duration', 0):.2f}s\n"
            
            # Acoustic stats
            acoustic = data.get('acoustic_features', {})
            prompt += f"  Mean Pitch: {acoustic.get('mean_pitch_hz', 'N/A')} Hz\n"
            prompt += f"  Pitch Variety (StdDev): {acoustic.get('pitch_variability_hz', 'N/A')} Hz\n"
            prompt += f"  Volume (RMS): {acoustic.get('mean_volume_rms', 'N/A')}\n"

        # 2. Transcript Section
        prompt += "\n--- TRANSCRIPT ---\n"
        for seg in transcript:
            prompt += f"[{seg['start_time']:.1f}s] {seg['speaker']}: {seg['text']}\n"
            
        return prompt

    def judge_debate(self, formatted_data: str) -> Dict:
        """Sends data to Gemini."""
        if not self.model:
            return {"error": "Judge model not initialized", "model": self.model_name}
            
        print("⚖️  Submitting debate data to Gemini...")
        try:
            response = self.model.generate_content(formatted_data)
            return json.loads(response.text)
        except Exception as e:
            print(f"❌ Judging error: {e}")
            return {"error": str(e), "model": self.model_name}