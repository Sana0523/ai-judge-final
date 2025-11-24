"""
Comprehensive test script for Phase 1: STT Pipeline
Tests all components: file upload, WebSocket, diarization
"""

import asyncio
import requests
import websockets
import pyaudio
import wave
import json
import time
from pathlib import Path
from diarization import SpeakerDiarizer, SimpleSpeakerSeparator

# Configuration
API_BASE_URL = "http://127.0.0.1:8000"
WS_BASE_URL = "ws://127.0.0.1:8000"
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024
TEST_RECORD_SECONDS = 10

class Phase1Tester:
    def __init__(self):
        self.results = {
            "health_check": False,
            "file_upload": False,
            "websocket_live": False,
            "diarization": False
        }
    
    def run_all_tests(self):
        """Run all Phase 1 tests."""
        print("\n" + "="*70)
        print("🧪 PHASE 1: STT PIPELINE - COMPREHENSIVE TEST SUITE")
        print("="*70 + "\n")
        
        # Test 1: Health Check
        self.test_health_check()
        
        # Test 2: File Upload Transcription
        self.test_file_upload()
        
        # Test 3: WebSocket Live Transcription
        asyncio.run(self.test_websocket_live())
        
        # Test 4: Diarization
        self.test_diarization()
        
        # Print final results
        self.print_results()
    
    def test_health_check(self):
        """Test 1: Health check endpoint."""
        print("📋 Test 1: Health Check")
        print("-" * 70)
        
        try:
            response = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Status: {data['status']}")
                print(f"   Model: {data['model']}")
                print(f"   Timestamp: {data['timestamp']}")
                self.results["health_check"] = True
            else:
                print(f"❌ Failed with status code: {response.status_code}")
        except Exception as e:
            print(f"❌ Error: {e}")
            print("   Make sure service.py is running!")
        
        print()
    
    def test_file_upload(self):
        """Test 2: File upload transcription."""
        print("📋 Test 2: File Upload Transcription")
        print("-" * 70)
        
        try:
            # Record audio
            print("🎤 Recording 5 seconds of audio...")
            print("   Speak clearly into your microphone!")
            audio_file = self.record_audio(duration=5, filename="test_upload.wav")
            
            # Upload for transcription
            print("📤 Uploading to server...")
            with open(audio_file, 'rb') as f:
                files = {'file': (audio_file.name, f, 'audio/wav')}
                data = {'speaker_id': 'speaker_1'}
                response = requests.post(
                    f"{API_BASE_URL}/transcribe/",
                    files=files,
                    data=data,
                    timeout=30
                )
            
            if response.status_code == 200:
                result = response.json()
                print("✅ Transcription successful!")
                print(f"   Speaker: {result['speaker']}")
                print(f"   Text: {result['transcription']}")
                print(f"   Duration: {result['duration_seconds']}s")
                print(f"   Processing Time: {result['processing_time_seconds']}s")
                print(f"   Segments: {len(result['segments'])}")
                
                # Show first few segments
                print("\n   📝 Sample segments:")
                for seg in result['segments'][:3]:
                    print(f"      [{seg['start_time']:.1f}s-{seg['end_time']:.1f}s] {seg['text'][:50]}...")
                
                self.results["file_upload"] = True
            else:
                print(f"❌ Failed with status code: {response.status_code}")
                print(f"   Response: {response.text}")
            
            # Cleanup
            audio_file.unlink()
            
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print()
    
    async def test_websocket_live(self):
        """Test 3: WebSocket live transcription."""
        print("📋 Test 3: WebSocket Live Transcription")
        print("-" * 70)
        
        try:
            ws_url = f"{WS_BASE_URL}/ws/transcribe?speaker_id=speaker_test&room_id=test_room"
            
            async with websockets.connect(ws_url) as websocket:
                print("✅ WebSocket connected!")
                print("🎤 Recording and streaming audio for 8 seconds...")
                print("   Speak into your microphone!")
                
                # Start recording task
                record_task = asyncio.create_task(
                    self.stream_audio_to_websocket(websocket, duration=8)
                )
                
                # Start receiving task
                received_count = 0
                receive_task = asyncio.create_task(
                    self.receive_websocket_transcripts(websocket)
                )
                
                # Wait for both tasks
                results = await asyncio.gather(record_task, receive_task, return_exceptions=True)
                
                if not any(isinstance(r, Exception) for r in results):
                    print("✅ WebSocket test completed successfully!")
                    self.results["websocket_live"] = True
                else:
                    print(f"⚠️  Test completed with some errors: {results}")
                
        except Exception as e:
            print(f"❌ WebSocket error: {e}")
        
        print()
    
    async def stream_audio_to_websocket(self, websocket, duration=8):
        """Stream audio to WebSocket."""
        audio = pyaudio.PyAudio()
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE
        )
        
        try:
            chunks_to_send = int(SAMPLE_RATE / CHUNK_SIZE * duration)
            for i in range(chunks_to_send):
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                await websocket.send(data)
                await asyncio.sleep(0.01)
        finally:
            stream.stop_stream()
            stream.close()
            audio.terminate()
    
    async def receive_websocket_transcripts(self, websocket):
        """Receive and display WebSocket transcripts."""
        print("\n   💬 Live transcriptions:")
        try:
            while True:
                message = await asyncio.wait_for(websocket.recv(), timeout=12)
                data = json.loads(message)
                
                if data["type"] == "partial":
                    result = data["data"]
                    print(f"   [{result['start_time']:.1f}s] {result['text']}")
                elif data["type"] == "final":
                    print(f"\n   📋 Final results: {len(data['data'])} segments")
                    break
        except asyncio.TimeoutError:
            print("   ⏱️  Receive timeout (expected)")
        except Exception as e:
            if "1000" not in str(e):  # Ignore normal closure
                print(f"   ⚠️  Receive ended: {e}")
    
    def test_diarization(self):
        """Test 4: Speaker diarization."""
        print("📋 Test 4: Speaker Diarization")
        print("-" * 70)
        
        try:
            # Import diarization module
            from diarization import SpeakerDiarizer, SimpleSpeakerSeparator
            
            print("🎤 Recording 10 seconds for diarization test...")
            print("   Try to have pauses or multiple people speaking!")
            audio_file = self.record_audio(duration=10, filename="test_diarization.wav")
            
            # Try advanced diarization first
            print("\n🔍 Testing advanced diarization (pyannote)...")
            diarizer = SpeakerDiarizer()
            
            if diarizer.pipeline:
                segments = diarizer.diarize(str(audio_file), num_speakers=2)
                print(f"✅ Found {len(set(s['speaker'] for s in segments))} speakers")
                print("\n   📊 Diarization results:")
                for seg in segments[:5]:
                    print(f"      {seg['speaker']}: {seg['start']:.1f}s - {seg['end']:.1f}s ({seg['duration']:.1f}s)")
                self.results["diarization"] = True
            else:
                print("⚠️  Pyannote not available, testing simple separator...")
                simple_sep = SimpleSpeakerSeparator()
                segments = simple_sep.detect_speaker_changes(str(audio_file))
                print(f"✅ Simple separation: {len(segments)} segments")
                for seg in segments[:5]:
                    print(f"      {seg['speaker']}: {seg['start']:.1f}s - {seg['end']:.1f}s")
                self.results["diarization"] = True
            
            # Cleanup
            audio_file.unlink()
            
        except ImportError:
            print("⚠️  Diarization module not found. Skipping test.")
        except Exception as e:
            print(f"❌ Error: {e}")
        
        print()
    
    def record_audio(self, duration=5, filename="test_audio.wav"):
        """Record audio from microphone."""
        audio = pyaudio.PyAudio()
        
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE
        )
        
        frames = []
        for _ in range(0, int(SAMPLE_RATE / CHUNK_SIZE * duration)):
            data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            frames.append(data)
        
        stream.stop_stream()
        stream.close()
        audio.terminate()
        
        # Save to file
        filepath = Path(filename)
        with wave.open(str(filepath), 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(audio.get_sample_size(pyaudio.paInt16))
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b''.join(frames))
        
        return filepath
    
    def print_results(self):
        """Print final test results."""
        print("\n" + "="*70)
        print("📊 PHASE 1 TEST RESULTS")
        print("="*70)
        
        total = len(self.results)
        passed = sum(self.results.values())
        
        for test_name, result in self.results.items():
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"{status} - {test_name.replace('_', ' ').title()}")
        
        print(f"\n{'='*70}")
        print(f"Score: {passed}/{total} tests passed ({passed/total*100:.0f}%)")
        print("="*70 + "\n")
        
        if passed == total:
            print("🎉 ALL TESTS PASSED! Phase 1 is complete!")
        else:
            print("⚠️  Some tests failed. Check the output above for details.")
# testing ...
if __name__ == "__main__":
    print("\n🚀 Starting Phase 1 comprehensive test suite...")
    print("⚠️  Make sure service.py is running before starting!")
    input("Press Enter to continue...")
    
    tester = Phase1Tester()
    tester.run_all_tests()