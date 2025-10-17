import argparse, json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def load_index(outdir: Path):
    index = faiss.read_index(str(outdir / "index.faiss"))
    chunks = json.loads((outdir / "chunks.json").read_text(encoding="utf-8"))
    meta = json.loads((outdir / "meta.json").read_text())
    return index, chunks, meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True, help="Your question / search text")
    ap.add_argument("--outdir", default="index")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    index, chunks, meta = load_index(outdir)

    model = SentenceTransformer(meta["model"])
    q_emb = model.encode(args.q, convert_to_numpy=True, normalize_embeddings=False).astype("float32")
    q_emb = q_emb.reshape(1, -1)
    faiss.normalize_L2(q_emb)

    sims, ids = index.search(q_emb, args.k)
    print(f"\nTop {args.k} results (cosine sim):\n")
    for rank, (idx, score) in enumerate(zip(ids[0], sims[0]), start=1):
        print(f"[{rank}] score={score:.4f}")
        print(chunks[idx][:600].replace("\n", " "))
        print("-" * 80)

if __name__ == "__main__":
    main()
