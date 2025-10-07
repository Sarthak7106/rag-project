# build_index.py
import os, glob, json
from tqdm import tqdm
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import nltk
nltk.download('punkt')
from nltk.tokenize import sent_tokenize

# For PDF and DOCX
import fitz  # PyMuPDF
from docx import Document

DATA_DIR = "data"
INDEX_PATH = "faiss.index"
META_PATH = "meta.json"
EMBED_MODEL = "all-MiniLM-L6-v2"   # good balance speed/quality

def read_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def read_pdf(path):
    text = []
    doc = fitz.open(path)
    for i in range(doc.page_count):
        page = doc.load_page(i)
        page_text = page.get_text("text")
        if page_text:
            text.append(f"[page:{i+1}] " + page_text)
    return "\n".join(text)

def read_docx(path):
    doc = Document(path)
    paras = [p.text for p in doc.paragraphs if p.text.strip() != ""]
    return "\n".join(paras)

def load_documents(data_dir):
    docs = []
    for path in glob.glob(os.path.join(data_dir, "*")):
        ext = os.path.splitext(path)[1].lower()
        if ext == ".txt":
            txt = read_txt(path)
        elif ext == ".pdf":
            txt = read_pdf(path)
        elif ext in (".docx", ".doc"):
            txt = read_docx(path)
        else:
            continue
        if txt.strip():  # only add non-empty text
            docs.append({"path": os.path.basename(path), "text": txt})
    return docs

def chunk_text(text, max_sentences=6):
    sents = sent_tokenize(text)
    chunks = []
    cur = []
    for s in sents:
        cur.append(s)
        if len(cur) >= max_sentences:
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        chunks.append(" ".join(cur))
    return chunks

def build_index(docs, model_name=EMBED_MODEL):
    if not docs:
        print("No documents found to index! Please add files in data/")
        return

    print(f"Building index for {len(docs)} documents...")
    model = SentenceTransformer(model_name)
    all_texts = []
    metas = []

    for doc in docs:
        chunks = chunk_text(doc["text"], max_sentences=6)
        print(f"{doc['path']} -> {len(chunks)} chunks")
        for i, c in enumerate(chunks):
            meta = {
                "source": doc["path"],
                "chunk_id": i,
                "text_preview": c[:300]
            }
            metas.append(meta)
            all_texts.append(c)

    if not all_texts:
        print("No chunks to encode! Please check your files.")
        return

    print(f"Total chunks to encode: {len(all_texts)}")
    embeddings = model.encode(all_texts, show_progress_bar=True, convert_to_numpy=True)

    dim = embeddings.shape[1]
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metas, f, indent=2)
    print(f"Saved FAISS index ({index.ntotal} vectors) -> {INDEX_PATH}")
    print(f"Saved metadata -> {META_PATH}")

if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    docs = load_documents(DATA_DIR)
    print(f"Found {len(docs)} documents:")
    for d in docs:
        print(f" - {d['path']} ({len(d['text'])} characters)")
    build_index(docs)
