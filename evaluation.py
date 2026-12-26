"""
Retrieval evaluation for ResearchMate.
Run: python evaluation.py
Add your own question / expected_page pairs to eval_questions.json.
This measures whether the expected page appears in the top-k retrieved results.
"""
import json
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PDF_PATH = "data/sample.pdf"
QUESTIONS_PATH = "eval_questions.json"
TOP_K = 4

def extract_and_chunk(path, chunk_size=900, overlap=150):
    reader = PdfReader(path)
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        for start in range(0, max(len(text), 1), chunk_size - overlap):
            piece = text[start:start + chunk_size].strip()
            if piece:
                chunks.append({"text": piece, "page": page_no})
    return chunks

def main():
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        cases = json.load(f)
    chunks = extract_and_chunk(PDF_PATH)
    if not chunks:
        raise SystemExit("No text extracted from data/sample.pdf")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vectors = model.encode([x["text"] for x in chunks], normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    hits = 0
    reciprocal_ranks = []
    for case in cases:
        q = model.encode([case["question"]], normalize_embeddings=True).astype("float32")
        _, ids = index.search(q, TOP_K)
        pages = [chunks[int(i)]["page"] for i in ids[0] if i >= 0]
        expected = case["expected_page"]
        rank = next((i + 1 for i, page in enumerate(pages) if page == expected), None)
        hits += int(rank is not None)
        reciprocal_ranks.append(1 / rank if rank else 0)
        print(f"Q: {case['question']}\nExpected page: {expected} | Retrieved: {pages} | Hit: {rank is not None}\n")
    total = len(cases)
    print(f"Recall@{TOP_K}: {hits / total:.2%}")
    print(f"MRR@{TOP_K}: {np.mean(reciprocal_ranks):.3f}")

if __name__ == "__main__":
    main()
