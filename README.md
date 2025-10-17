---

## README.md

### Description

This assessment implements a small pipeline to vectorize a PDF and perform text similarity search.
It extracts text from a PDF (local or online), splits it into chunks, creates embeddings using a Sentence-BERT model, and stores them in a FAISS index for querying.

---

### Setup

Create a virtual environment and install dependencies (CPU-only).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install "torch==2.3.1" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

### How to Run

**Step 1: Build the index**

```bash
python index.py --file "./docs/AI_Engineering_Book.pdf" --outdir "./index_book"
```

This reads the PDF, extracts text, chunks it, creates embeddings, and saves:

```
index_book/
 ├── index.faiss
 ├── embeddings.npy
 ├── chunks.json
 └── meta.json
```

**Step 2: Query the index**

```bash
python query.py --q "Explain the core topics from chapter 2" --outdir "./index_book"
```

---

### Output Example

```
Top 5 results (cosine sim):

[1] score=0.4772
If you want a quick refresh, the book’ s GitHub repository has pointers to helpful resources. In this chapter , I’ll cover a few core concepts immediately relevant to the discussion. This chapter is the most technically challenging one for me to write, not because of the complexity of the concepts, but because of the broad scope these concepts cover . I suspect it might also be technically challenging to read. If, at any point, you feel like you’re diving too deep into details that aren’ t relevant to your work, feel free to skip. There’ s a lot to discuss. Let’ s dive in!  Finetuning Overview
--------------------------------------------------------------------------------
[2] score=0.4357
Thanks to Tal Kachman for jumping in at the last minute to push the Finetuning chapter over the finish line.
```
<img width="1193" height="765" alt="image" src="https://github.com/user-attachments/assets/de7c7f9b-333b-456b-ab3b-6f1a9dff046a" />

---

### Notes

* Uses **Sentence-BERT (`all-MiniLM-L6-v2`)** for embedding text locally.
* Works completely offline using **FAISS (CPU)**.
* For scanned PDFs, OCR would be required (not included here).
* Default chunk size and overlap can be changed through arguments if needed.

---
