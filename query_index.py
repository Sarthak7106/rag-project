# query_index.py
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

INDEX_PATH = "faiss.index"
META_PATH = "meta.json"
EMBED_MODEL = "all-MiniLM-L6-v2"

def load_index_and_meta():
    index = faiss.read_index(INDEX_PATH)
    metas = json.load(open(META_PATH, "r", encoding="utf-8"))
    return index, metas

def query(query_text, k=5, model_name=EMBED_MODEL):
    model = SentenceTransformer(model_name)
    index, metas = load_index_and_meta()
    q_emb = model.encode([query_text], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    scores, idxs = index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        meta = metas[idx]
        results.append({
            "score": float(score),
            "source": meta["source"],
            "chunk_id": meta["chunk_id"],
            "text": meta["text_preview"]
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
            print(f"{i}. (score={r['score']:.3f}) {r['source']} chunk#{r['chunk_id']}")
            print("   ", r['text'][:400], "\n")
