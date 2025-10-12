import pytesseract
from PIL import Image
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import pickle

# --- CONFIGURATION ---
# Set path for Tesseract if not in PATH
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Define the directory where your source documents are located
DATA_DIR = "data" 
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')

# FAISS and metadata paths
FAISS_INDEX_PATH = "vectorstore/faiss_index.bin"
META_PATH = "vectorstore/index.pkl"
# --- END CONFIGURATION ---

# Load embedding model
print("Loading sentence transformer model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Model loaded.")

def load_index():
    """Loads the FAISS index and metadata if they exist, otherwise creates new ones."""
    if os.path.exists(FAISS_INDEX_PATH):
        print("Loading existing FAISS index...")
        index = faiss.read_index(FAISS_INDEX_PATH)
        with open(META_PATH, 'rb') as f:
            metadata = pickle.load(f)
        print("✅ Index and metadata loaded.")
    else:
        print("No existing index found. Creating a new one.")
        index = faiss.IndexFlatL2(384)  # 384-dim for all-MiniLM-L6-v2
        metadata = []
    return index, metadata

def save_index(index, metadata):
    """Saves the FAISS index and metadata."""
    print("Saving index and metadata...")
    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(META_PATH, 'wb') as f:
        pickle.dump(metadata, f)
    print("✅ Index and metadata saved.")

def extract_text_from_image(image_path):
    """Extracts text from a single image file using Tesseract OCR."""
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        print(f"❌ Could not process image {os.path.basename(image_path)}: {e}")
        return None

def process_and_index_images():
    """Scans the data directory, extracts text from images, and adds them to the index."""
    index, metadata = load_index()
    
    print(f"\nScanning for images in '{DATA_DIR}' directory...")
    
    # Get a list of already indexed paths to avoid duplicates
    indexed_paths = {item['path'] for item in metadata if item['type'] == 'image'}
    
    for filename in os.listdir(DATA_DIR):
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            image_path = os.path.join(DATA_DIR, filename)
            
            if image_path in indexed_paths:
                print(f"⏭️  Skipping '{filename}', already indexed.")
                continue

            print(f"🖼️  Processing new image: {filename}")
            text = extract_text_from_image(image_path)
            
            if text:
                print(f"   Extracted {len(text.split())} words. Embedding and indexing...")
                embedding = model.encode([text])
                index.add(np.array(embedding, dtype='float32'))
                metadata.append({"type": "image", "path": image_path, "content": text})
                print(f"   ✅ Added '{filename}' to the index.")
            else:
                print(f"   ⚠️ No text found in '{filename}'.")
    
    save_index(index, metadata)
    print("\n🚀 Image indexing complete!")


if __name__ == "__main__":
    process_and_index_images()