import asyncio
import websockets
import sounddevice as sd
import numpy as np
import soundfile as sf
import io

async def send_audio():
    uri = "ws://localhost:8765"
    async with websockets.connect(uri) as websocket:
        duration = 5  # seconds
        fs = 16000
        print("Recording...")
        audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()
        memfile = io.BytesIO()
        sf.write(memfile, audio, fs, format="WAV")
        memfile.seek(0)
        await websocket.send(memfile.read())
        resp = await websocket.recv()
        print(resp)

asyncio.run(send_audio())
