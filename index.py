import argparse, json, os, re
from pathlib import Path
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from tqdm import tqdm

# --- Simple cleaner & splitter ---
def clean_text(txt: str) -> str:
    txt = txt.replace("\x00", " ")
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()

def chunk_text(text: str, chunk_size=800, overlap=150):
    # character-based sliding window to avoid extra deps
    text = text.strip()
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        # try to cut at a sentence boundary near the end
        if end < n:
            period = chunk.rfind(". ")
            if period != -1 and period > chunk_size * 0.6:
                end = start + period + 1
                chunk = text[start:end]
        chunks.append(chunk.strip())
        start = max(end - overlap, end)  # ensure progress
    # remove tiny chunks
    return [c for c in chunks if len(c) > 40]

def fetch_pdf_to_bytes(url: str) -> bytes:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    ct = r.headers.get("content-type","")
    if "pdf" not in ct.lower() and not url.lower().endswith(".pdf"):
        print(f"Warning: content-type looks like {ct}. Still trying to parse as PDF.")
    return r.content

def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    from io import BytesIO
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception as e:
            print(f"Page {i} extract error: {e}")
    return "\n\n".join(pages)

def build_faiss_index(embeddings: np.ndarray):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine via normalized vectors
    # Normalize to unit length for cosine sim with inner product
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    return index

def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="Direct URL of the PDF")
    group.add_argument("--file", help="Path to a local PDF file")

    ap.add_argument("--outdir", default="index", help="Where to store the index files")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--chunk_size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=150)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.url:
        print("Downloading PDF...")
        pdf_bytes = fetch_pdf_to_bytes(args.url)
    else:
        print(f"Reading local PDF: {args.file}")
        pdf_bytes = Path(args.file).read_bytes()

    print("Extracting text...")
    text = extract_text_from_pdf_bytes(pdf_bytes)
    text = clean_text(text)

    if not text or len(text) < 50:
        raise SystemExit("No meaningful text extracted. Is this a scanned/image PDF? (Use OCR pipeline if so.)")

    print("Chunking...")
    chunks = chunk_text(text, args.chunk_size, args.overlap)
    print(f"Total chunks: {len(chunks)}")

    print("Loading embedding model:", args.model)
    model = SentenceTransformer(args.model)
    print("Embedding chunks...")
    embeddings = []
    for c in tqdm(chunks):
        emb = model.encode(c, convert_to_numpy=True, normalize_embeddings=False)
        embeddings.append(emb)
    embeddings = np.vstack(embeddings).astype("float32")

    print("Building FAISS index...")
    index = build_faiss_index(embeddings)

    # Persist
    faiss.write_index(index, str(outdir / "index.faiss"))
    np.save(outdir / "embeddings.npy", embeddings)
    with open(outdir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    meta = {
        "source_url": args.url,
        "model": args.model,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "num_chunks": len(chunks),
    }
    with open(outdir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Done. Saved to {outdir.resolve()}")

if __name__ == "__main__":
    main()
