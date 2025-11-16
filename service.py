import uvicorn
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import time
import whisper
import os
import tempfile
from contextlib import asynccontextmanager
import asyncio
import numpy as np
from typing import Dict, List
from datetime import datetime
import json

# --- Configuration ---
SAMPLE_RATE = 16000
CHUNK_DURATION_SECONDS = 2
CHUNK_SIZE_BYTES = CHUNK_DURATION_SECONDS * SAMPLE_RATE * 2

# --- Model Loading ---
print("Loading Whisper model...")
model = whisper.load_model("base")
print("Whisper model loaded successfully.")

# --- Application Lifecycle ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown events for the application."""
    print("AI Debate Judge STT Service is starting up.")
    yield
    print("AI Debate Judge STT Service is shutting down.")

# --- FastAPI App Initialization ---
app = FastAPI(
    title="AI Debate Judge - Speech-to-Text Service",
    description="An API to transcribe audio using the Whisper model via file upload or live WebSocket.",
    version="2.0.0",
    lifespan=lifespan
)

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update with specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Helper function for chunk transcription ---
async def transcribe_chunk(audio_data: bytes, chunk_start_time: float, speaker_id: str = "speaker_1"):
    """Transcribe a single chunk with timestamp and speaker info."""
    if not audio_data or len(audio_data) < 1000:  # Skip very small chunks
        return None
    
    # Convert raw bytes to NumPy array
    audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
    
    try:
        def run_transcription():
            return model.transcribe(audio_np, fp16=False, language="en")
        
        result = await asyncio.to_thread(run_transcription)
        text = result["text"].strip()
        
        if not text:
            return None
        
        # Calculate timing
        duration = len(audio_data) / (SAMPLE_RATE * 2)
        
        return {
            "speaker": speaker_id,
            "text": text,
            "start_time": round(chunk_start_time, 2),
            "end_time": round(chunk_start_time + duration, 2),
            "confidence": result.get("language_probability", 0.0),
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        print(f"Error during chunk transcription: {e}")
        return None

# --- LIVE WebSocket Endpoint ---
@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    """Handles real-time audio streaming and transcription over a WebSocket."""
    await websocket.accept()
    
    # Get speaker ID from query params (default to speaker_1)
    speaker_id = websocket.query_params.get("speaker_id", "speaker_1")
    room_id = websocket.query_params.get("room_id", "default")
    
    print(f"WebSocket connected: Room={room_id}, Speaker={speaker_id}")
    
    audio_buffer = bytearray()
    transcription_tasks = set()
    total_audio_time = 0.0
    
    try:
        while True:
            data = await websocket.receive_bytes()
            audio_buffer.extend(data)
            
            # Process audio in chunks
            while len(audio_buffer) >= CHUNK_SIZE_BYTES:
                chunk_to_process = audio_buffer[:CHUNK_SIZE_BYTES]
                audio_buffer = audio_buffer[CHUNK_SIZE_BYTES:]
                
                print(f"[{speaker_id}] Processing chunk at {total_audio_time}s")
                
                # Create transcription task
                task = asyncio.create_task(
                    transcribe_chunk(bytes(chunk_to_process), total_audio_time, speaker_id)
                )
                transcription_tasks.add(task)
                
                # Callback when transcription completes
                def task_done_callback(t: asyncio.Task):
                    transcription_tasks.discard(t)
                    if t.exception():
                        print(f"Task failed: {t.exception()}")
                        return
                    
                    result = t.result()
                    if result:
                        print(f"[{speaker_id}] Transcript: {result['text']}")
                        # Send result without blocking
                        asyncio.create_task(websocket.send_json({
                            "type": "partial",
                            "data": result
                        }))
                
                task.add_done_callback(task_done_callback)
                total_audio_time += CHUNK_DURATION_SECONDS

    except WebSocketDisconnect:
        print(f"[{speaker_id}] WebSocket disconnected. Processing remaining audio...")
        
        # Process final chunk if exists
        if len(audio_buffer) > 1000:  # Only if significant audio remains
            print(f"[{speaker_id}] Processing final chunk of {len(audio_buffer)} bytes...")
            final_task = asyncio.create_task(
                transcribe_chunk(bytes(audio_buffer), total_audio_time, speaker_id)
            )
            transcription_tasks.add(final_task)
        
        # Wait for all pending tasks
        if transcription_tasks:
            results = await asyncio.gather(*transcription_tasks, return_exceptions=True)
            print(f"[{speaker_id}] All transcription tasks completed.")
            
            # Try to send final results (may fail if connection fully closed)
            final_results = [r for r in results if r and not isinstance(r, Exception)]
            if final_results:
                try:
                    await websocket.send_json({
                        "type": "final",
                        "data": final_results,
                        "total_duration": total_audio_time
                    })
                except:
                    print(f"[{speaker_id}] Could not send final results (connection closed)")
        
        print(f"[{speaker_id}] Session ended. Total duration: {total_audio_time}s")
    
    except Exception as e:
        print(f"[{speaker_id}] Unexpected error: {e}")
        await websocket.close(code=1011, reason="Internal error")

# --- File Upload Endpoint ---
@app.post("/transcribe/", tags=["Transcription"])
async def transcribe_audio(
    file: UploadFile = File(...),
    speaker_id: str = "speaker_1"
):
    """Handles transcription of a single uploaded audio file with timestamps."""
    start_time = time.time()
    print(f"Starting transcription for {file.filename} (Speaker: {speaker_id})...")
    
    # Write file to temp location
    def sync_write_file(content):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            temp_file.write(content)
            return temp_file.name

    content = await file.read()
    temp_audio_path = await asyncio.to_thread(sync_write_file, content)
    print(f"Saved temporary audio file to {temp_audio_path}")
    
    try:
        # Transcribe with word-level timestamps
        def sync_transcribe_file():
            return model.transcribe(
                temp_audio_path, 
                fp16=False, 
                language="en",
                word_timestamps=True
            )

        result = await asyncio.to_thread(sync_transcribe_file)
        
        # Extract segments with timestamps
        segments = []
        for segment in result.get("segments", []):
            segments.append({
                "speaker": speaker_id,
                "text": segment["text"].strip(),
                "start_time": round(segment["start"], 2),
                "end_time": round(segment["end"], 2),
                "confidence": segment.get("avg_logprob", 0.0)
            })
        
        transcription_text = result["text"].strip()
        print("Transcription completed successfully!")
        
    except Exception as e:
        print(f"Error occurred during transcription: {e}")
        return {"error": "Transcription failed", "details": str(e)}
    finally:
        await asyncio.to_thread(os.remove, temp_audio_path)
        print(f"Temporary file {temp_audio_path} deleted")
        
    end_time = time.time()
    processing_time = round(end_time - start_time, 2)
    print(f"Transcription completed in {processing_time} seconds")
    
    return {
        "filename": file.filename,
        "speaker": speaker_id,
        "transcription": transcription_text,
        "segments": segments,
        "processing_time_seconds": processing_time,
        "duration_seconds": segments[-1]["end_time"] if segments else 0
    }

# --- Health Check Endpoint ---
@app.get("/health", tags=["System"])
async def health_check():
    """Check if the service is running."""
    return {
        "status": "healthy",
        "model": "whisper-base",
        "timestamp": datetime.utcnow().isoformat()
    }

# --- Get Transcription Stats ---
@app.get("/stats", tags=["System"])
async def get_stats():
    """Get service statistics."""
    return {
        "model": "whisper-base",
        "sample_rate": SAMPLE_RATE,
        "chunk_duration": CHUNK_DURATION_SECONDS,
        "supported_formats": ["wav", "mp3", "m4a", "flac"]
    }

if __name__ == "__main__":
    print("Starting the Uvicorn server for the STT service...")
    uvicorn.run(app, host="0.0.0.0", port=8000)