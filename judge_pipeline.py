# judge_pipeline.py
import json
from google import genai
from typing import Dict, List
import os

# --- Configuration ---
# Ensure your GEMINI_API_KEY is set as an environment variable (or load from .env)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
JUDGE_MODEL = 'gemini-2.5-pro' # Use Pro for better reasoning and JSON compliance

class JudgePipeline:
    """
    Manages the overall AI judging process by compiling data and querying the LLM.
    """
    
    def __init__(self, prompt: str, schema: Dict):
        self.system_prompt = prompt
        self.output_schema = schema
    
    def format_debate_data(self, transcript: List[Dict], stats: Dict) -> str:
        """Compiles the transcript and statistics into a single, clean prompt string."""
        
        # 1. Compile Speaker Statistics
        stats_str = "--- Speaker Statistics ---\n"
        for speaker, data in stats.items():
            stats_str += f"\nSpeaker: {speaker}\n"
            # Text/Pace stats from Diarization module
            stats_str += f"  WPM: {data.get('words_per_minute', 0)} | Total Time: {round(data.get('total_time', 0), 2)}s\n"
            stats_str += f"  Avg Pause: {round(data.get('avg_pause_duration', 0), 2)}s | Total Pause: {round(data.get('total_pause_time', 0), 2)}s\n"
            # Acoustic stats from feature_extractor.py
            acoustic = data.get('acoustic_features', {})
            stats_str += f"  Mean Pitch: {acoustic.get('mean_pitch_hz', 0)}Hz | Volatility: {acoustic.get('pitch_variability_hz', 0)}Hz\n"
            stats_str += f"  Mean Volume: {acoustic.get('mean_volume_rms', 0)}\n"
            
        # 2. Compile Full Transcript
        transcript_str = "\n--- Debate Transcript (Chronological) ---\n"
        for seg in transcript:
            # We can use the confidence score to inform the Evidence/Clarity score
            confidence = seg.get('confidence', 0.0)
            transcript_str += f"[{seg['start_time']}s] {seg['speaker']} (Conf: {confidence:.2f}): {seg['text']}\n"
        
        return stats_str + "\n" + transcript_str

    def judge_debate(self, debate_data: str) -> Dict:
        """Sends compiled data to Gemini Pro for scoring."""
        print("Submitting data to Gemini Pro for judging...")
        
        try:
            response = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=[self.system_prompt, debate_data],
                config=genai.types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=self.output_schema
                )
            )
            
            # The response text will be a valid JSON string matching the schema
            return json.loads(response.text)
            
        except Exception as e:
            print(f"❌ Error during Gemini Pro call: {e}")
            return {"error": "LLM Judging Failed", "details": str(e)}



# Define this as a constant in judge_pipeline.py
SYSTEM_PROMPT = """
You are an unbiased, professional AI Debate Judge. Your task is to analyze the provided debate transcript and speaker statistics and score each speaker (SPEAKER_00 and SPEAKER_01) on a scale of 1 to 10 for three key categories.

--- SCORING GUIDELINES ---
1. Logic & Argument Coherence:
   - Analyze the textual flow. Is the argument easy to follow? Are there non-sequiturs or leaps of logic?
   
2. Evidence & Facts:
   - Look for specific mentions of data, facts, or concrete examples in the text.
   - Use the Whisper Confidence score for each segment as an *indicator* of clarity and certainty, which often correlates with strong factual delivery.

3. Delivery & Clarity:
   - Use the 'WPM' to judge pace (ideal is 140-160 WPM).
   - Use 'Total Pause' and 'Avg Pause' to check for fluency and hesitation.
   - Use 'Mean Pitch' and 'Mean Volume' to assess vocal projection and tone. A highly varied pitch or very low volume suggests poor delivery.

--- INSTRUCTION ---
1. Review the Speaker Statistics and the full Debate Transcript provided below.
2. Score each speaker for the three categories (1-10).
3. Determine a single 'overall_winner'.
4. Provide constructive, detailed feedback for each speaker.
5. You MUST respond with a single JSON object that strictly adheres to the provided JSON Schema.
"""