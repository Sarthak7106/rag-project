# audio_index_server.py
import asyncio
import websockets
import io
import soundfile as sf
from vosk import Model, KaldiRecognizer
from sentence_transformers import SentenceTransformer
import faiss
import json
import os
model_path = r"C:\Users\SHREYAS URADE\Desktop\rag-project\models\vosk-model-small-en-us-0.15"
print("Contents:", os.listdir(model_path))
print("Full path exists:", os.path.exists(model_path))



vosk_model = Model(r"C:\Users\SHREYAS URADE\Desktop\rag-project\models\vosk-model-small-en-us-0.15")


# Load FAISS index and metadata
index = faiss.read_index("faiss.index")
with open("meta.json", "r") as f:
    metas = json.load(f)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load Vosk model (offline STT)
#vosk_model = Model("vosk-model-small-en-us-0.15")  # download if needed

def transcribe_audio(audio_bytes):
    audio, samplerate = sf.read(io.BytesIO(audio_bytes))
    rec = KaldiRecognizer(vosk_model, samplerate)
    rec.AcceptWaveform(audio.tobytes())
    result = rec.Result()
    text = json.loads(result).get("text", "")
    return text

def embed_and_add(text, source="live_audio"):
    chunk_id = len(metas)
    embedding = model.encode([text], convert_to_numpy=True)
    faiss.normalize_L2(embedding)
    index.add(embedding)
    metas.append({
        "source": source,
        "chunk_id": chunk_id,
        "text_preview": text[:200]
    })
    print(f"Added chunk {chunk_id}: {text[:50]}...")

async def handler(websocket):
    async for message in websocket:
        text = transcribe_audio(message)
        if text.strip():
            embed_and_add(text)
            await websocket.send(f"Chunk added: {text[:50]}...")
        else:
            await websocket.send("No speech detected.")

async def main():
    async with websockets.serve(handler, "localhost", 8765):
        print("WebSocket server running on ws://localhost:8765")
        await asyncio.Future()  # run forever

asyncio.run(main())
