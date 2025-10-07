import asyncio
import websockets
import sounddevice as sd
import numpy as np
import io
import soundfile as sf

async def send_audio():
    uri = "ws://localhost:8765"
    async with websockets.connect(uri) as websocket:
        print("🎤 Recording 5 seconds of audio...")
        duration = 5
        fs = 16000  # sample rate
        recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
        sd.wait()

        # Convert audio to bytes
        buf = io.BytesIO()
        sf.write(buf, recording, fs, format='WAV')
        audio_bytes = buf.getvalue()

        # Send to server
        await websocket.send(audio_bytes)

        # Receive server’s response
        response = await websocket.recv()
        print("🧠 Server response:", response)

asyncio.run(send_audio())
