import uvicorn
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import whisper
import os
import tempfile
from contextlib import asynccontextmanager
import asyncio
import numpy as np
from datetime import datetime
import json
import time
from dotenv import load_dotenv

# --- Custom Modules ---
from diarization import SpeakerDiarizer
from judge_pipeline import JudgePipeline

load_dotenv()

# --- Configuration ---
SAMPLE_RATE = 16000
CHUNK_DURATION_SECONDS = 2.0
CHUNK_SIZE_BYTES = int(CHUNK_DURATION_SECONDS * SAMPLE_RATE * 2)

# --- Global Components ---
model = None
diarizer = None
judge = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, diarizer, judge
    print("🚀 Starting AI Debate Judge Service...")
    
    print("   1. Loading Whisper...")
    model = whisper.load_model("base")
    
    print("   2. Loading Diarizer...")
    diarizer = SpeakerDiarizer()
    
    print("   3. Initializing Judge (Gemini)...")
    judge = JudgePipeline()
    
    print("✅ Service Ready.")
    yield
    print("🛑 Service Stopped.")

app = FastAPI(title="AI Debate Judge API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- WebSocket (Live) ---
async def transcribe_chunk(audio_data: bytes, chunk_start_time: float, speaker_id: str):
    if len(audio_data) < 1000: return None
    audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
    try:
        result = await asyncio.to_thread(model.transcribe, audio_np, fp16=False, language="en")
        text = result["text"].strip()
        if not text: return None
        return {
            "speaker": speaker_id,
            "text": text,
            "start_time": round(chunk_start_time, 2),
            "end_time": round(chunk_start_time + (len(audio_data)/(SAMPLE_RATE*2)), 2)
        }
    except: return None

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    speaker_id = websocket.query_params.get("speaker_id", "speaker_1")
    audio_buffer = bytearray()
    total_time = 0.0
    
    try:
        while True:
            data = await websocket.receive_bytes()
            audio_buffer.extend(data)
            while len(audio_buffer) >= CHUNK_SIZE_BYTES:
                chunk = audio_buffer[:CHUNK_SIZE_BYTES]
                audio_buffer = audio_buffer[CHUNK_SIZE_BYTES:]
                result = await transcribe_chunk(bytes(chunk), total_time, speaker_id)
                if result: await websocket.send_json({"type": "partial", "data": result})
                total_time += CHUNK_DURATION_SECONDS
    except WebSocketDisconnect:
        print(f"WS Disconnected: {speaker_id}")

# --- File Upload (Full Pipeline) ---
@app.post("/transcribe/")
async def transcribe_audio(file: UploadFile = File(...)):
    print(f"📂 Processing: {file.filename}")
    start_time = time.perf_counter()
    
    # 1. Save Temp File
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        temp_path = tmp.name
    
    try:
        # 2. Whisper
        print("   📝 Transcribing...")
        trans_result = await asyncio.to_thread(model.transcribe, temp_path, fp16=False, language="en", word_timestamps=True)
        
        # Format Whisper output
        raw_segments = [{
            "text": s["text"].strip(),
            "start_time": round(s["start"], 2),
            "end_time": round(s["end"], 2),
            "confidence": s.get("avg_logprob", 0.0)
        } for s in trans_result.get("segments", [])]

        # 3. Diarization
        print("   🗣️  Diarizing...")
        diar_segments = diarizer.diarize(temp_path)
        
        # 4. Merge & Stats (w/ Acoustic Features)
        print("   📊 Analyzing Features...")
        merged = diarizer.merge_with_transcription(raw_segments, diar_segments)
        stats = diarizer.get_speaker_statistics(merged, temp_path)
        
        # 5. AI Judge
        print("   ⚖️  Judging...")
        formatted_data = judge.format_debate_data(merged, stats)
        verdict = judge.judge_debate(formatted_data)
        combined_text = " ".join(seg["text"] for seg in merged).strip()
        duration_seconds = round(raw_segments[-1]["end_time"], 2) if raw_segments else 0.0
        dominant_speaker = max(stats.items(), key=lambda x: x[1].get("total_time", 0))[0] if stats else "UNKNOWN"
        processing_time = round(time.perf_counter() - start_time, 2)
        
        return {
            "speaker": dominant_speaker,
            "transcription": combined_text,
            "duration_seconds": duration_seconds,
            "processing_time_seconds": processing_time,
            "segments": merged,
            "statistics": stats,
            "ai_judgement": verdict
        }

    except Exception as e:
        print(f"❌ Pipeline Error: {e}")
        return {"error": str(e)}
    finally:
        if os.path.exists(temp_path): os.remove(temp_path)

@app.get("/health")
async def health_check():
    status = "healthy" if all([model, diarizer, judge]) else "initializing"
    judge_model = getattr(judge, "model_name", "unknown") if judge else "unknown"
    return {
        "status": status,
        "model": judge_model,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "components": {
            "whisper_loaded": model is not None,
            "diarizer_loaded": diarizer is not None,
            "judge_loaded": judge is not None
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)