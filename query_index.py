# query_index.py
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle # CHANGED: Added pickle for loading metadata

# CHANGED: Updated paths to match your vectorstore
INDEX_PATH = "vectorstore/faiss_index.bin"
META_PATH = "vectorstore/index.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"

def load_index_and_meta():
    index = faiss.read_index(INDEX_PATH)
    # CHANGED: Use pickle.load for .pkl files
    with open(META_PATH, "rb") as f:
        metas = pickle.load(f)
    return index, metas

def query(query_text, k=5, model_name=EMBED_MODEL):
    model = SentenceTransformer(model_name)
    index, metas = load_index_and_meta()
    q_emb = model.encode([query_text], convert_to_numpy=True)

    # CHANGED: Removed normalization for L2 distance search
    # faiss.normalize_L2(q_emb)

    scores, idxs = index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        meta = metas[idx]
        # CHANGED: Mapped the correct metadata keys
        results.append({
            "score": float(score),
            "source": meta.get("path", "N/A"), # Use "path" instead of "source"
            "chunk_id": meta.get("chunk_id", 0), # Added .get() for safety
            "text": meta.get("content", "") # Use "content" instead of "text_preview"
        })
    return results

if __name__ == "__main__":
    print("Type queries (type exit to quit).")
    while True:
        q = input("Query> ").strip()
        if q.lower() in ("exit","quit"):
            break
        res = query(q, k=5)
        print("\nTop results:")
        for i,r in enumerate(res, 1):
            # For L2 distance, a lower score is better
            print(f"{i}. (score={r['score']:.3f}) {r['source']} chunk#{r['chunk_id']}")
            print("   ", r['text'][:400], "\n")