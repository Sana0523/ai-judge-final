import asyncio
import websockets
import pyaudio
import json
from datetime import datetime

# --- Configuration ---
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024  # Small chunks for low latency
WEBSOCKET_URL = "ws://127.0.0.1:8000/ws/transcribe"

class LiveTranscriptionClient:
    def __init__(self, speaker_id="speaker_1", room_id="test_room"):
        self.speaker_id = speaker_id
        self.room_id = room_id
        self.websocket_url = f"{WEBSOCKET_URL}?speaker_id={speaker_id}&room_id={room_id}"
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.websocket = None
        self.is_recording = False
        
    async def start(self):
        """Start the live transcription session."""
        print("=" * 60)
        print(f"🎤 Live Transcription Client")
        print(f"Speaker: {self.speaker_id} | Room: {self.room_id}")
        print("=" * 60)
        
        try:
            # Connect to WebSocket
            print(f"Connecting to {self.websocket_url}...")
            self.websocket = await websockets.connect(self.websocket_url)
            print("✅ Connected to server!")
            
            # Start audio recording and transcription tasks
            await asyncio.gather(
                self.record_and_send(),
                self.receive_transcriptions()
            )
            
        except KeyboardInterrupt:
            print("\n\n⏹️  Stopping transcription...")
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            await self.cleanup()
    
    async def record_and_send(self):
        """Record audio from microphone and send to server."""
        print("\n🔴 Recording started. Speak into your microphone...")
        print("Press Ctrl+C to stop.\n")
        
        # Open audio stream
        self.stream = self.audio.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE
        )
        
        self.is_recording = True
        
        try:
            while self.is_recording:
                # Read audio chunk
                audio_data = self.stream.read(CHUNK_SIZE, exception_on_overflow=False)
                
                # Send to server
                await self.websocket.send(audio_data)
                
                # Small delay to prevent overwhelming the server
                await asyncio.sleep(0.01)
                
        except Exception as e:
            print(f"Recording error: {e}")
            self.is_recording = False
    
    async def receive_transcriptions(self):
        """Receive and display transcriptions from server."""
        try:
            while True:
                message = await self.websocket.recv()
                data = json.loads(message)
                
                if data["type"] == "partial":
                    # Partial transcription (live)
                    result = data["data"]
                    timestamp = datetime.fromisoformat(result["timestamp"]).strftime("%H:%M:%S")
                    print(f"[{timestamp}] {result['speaker']}: {result['text']}")
                    print(f"   └─ Time: {result['start_time']:.1f}s - {result['end_time']:.1f}s | Confidence: {result['confidence']:.2f}\n")
                
                elif data["type"] == "final":
                    # Final results when disconnected
                    print("\n" + "=" * 60)
                    print("📋 FINAL TRANSCRIPTION RESULTS")
                    print("=" * 60)
                    for result in data["data"]:
                        print(f"[{result['start_time']:.1f}s - {result['end_time']:.1f}s] {result['text']}")
                    print(f"\nTotal Duration: {data['total_duration']:.1f}s")
                    print("=" * 60)
                    
        except websockets.exceptions.ConnectionClosed:
            print("\n📡 Connection closed by server")
        except Exception as e:
            print(f"\nReceive error: {e}")
    
    async def cleanup(self):
        """Clean up resources."""
        self.is_recording = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        
        if self.audio:
            self.audio.terminate()
        
        if self.websocket:
            await self.websocket.close()
        
        print("\n✅ Cleanup completed")

async def main():
    # Get speaker configuration
    print("Enter speaker ID (default: speaker_1): ", end="")
    speaker_id = input().strip() or "speaker_1"
    
    print("Enter room ID (default: test_room): ", end="")
    room_id = input().strip() or "test_room"
    
    # Create and start client
    client = LiveTranscriptionClient(speaker_id, room_id)
    await client.start()

if __name__ == "__main__":
    asyncio.run(main())