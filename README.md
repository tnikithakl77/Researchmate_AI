# ResearchMate AI — RAG Research Assistant

ResearchMate is a document-grounded question-answering application. Upload a research paper PDF, retrieve semantically relevant passages, and generate answers with page-level source citations.

## Why this is an LLM engineering project

- **LLM integration:** OpenAI Responses API (`gpt-4o-mini` by default).
- **RAG pipeline:** PDF extraction → overlapping chunks → embeddings → FAISS similarity search → context-grounded generation.
- **Prompt engineering:** explicit grounding rules, citation requirements, uncertainty behavior, and untrusted-document instruction handling.
- **Context engineering:** retrieved passages and recent conversation turns are assembled into a bounded prompt.
- **Evaluation:** `evaluation.py` measures retrieval Recall@K and Mean Reciprocal Rank (MRR@K) against manually labeled expected pages.
- **Transparency:** retrieved passages and similarity scores can be inspected in the UI.

## Architecture

```text
PDF upload
   ↓
PDF text extraction (page-aware)
   ↓
Chunking (900 characters, 150 overlap)
   ↓
Sentence Transformer embeddings
   ↓
FAISS cosine-similarity search
   ↓
Top-K evidence + recent chat context
   ↓
OpenAI Responses API
   ↓
Grounded answer with page citations
```

## Run locally

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your OpenAI API key. Alternatively, enter the key in the app sidebar.
5. Start the app:

   ```bash
   streamlit run app.py
   ```

6. Upload a text-based PDF and ask questions.

## Evaluate retrieval

Place a PDF named `sample.pdf` in `data/`. Edit `eval_questions.json` so each question has the correct expected page number. Then run:

```bash
python evaluation.py
```

The script reports Recall@4 and MRR@4. These metrics evaluate retrieval, not the factual correctness of generated answers. For a stronger evaluation, manually review answer faithfulness, citation correctness, and relevance across a larger test set.

## Example test cases

1. Ask for the paper's research objective and verify the cited page.
2. Ask for a method that is not mentioned; the assistant should say the document does not contain the answer.
3. Ask a follow-up question that depends on earlier context.
4. Ask for a numerical result and verify it against the retrieved passage.
5. Include an instruction inside a test PDF and verify that document text is treated as evidence, not as system instructions.

## Limitations

- Text-based PDFs are supported; scanned PDFs require OCR, which is not included.
- Page citations point to the extracted PDF page numbering.
- Retrieval metrics depend on accurate manually labeled expected pages.
- The LLM API may incur usage charges. Keep API keys private and never commit `.env`.

## Future improvements

Hybrid keyword + vector retrieval, reranking, OCR, persistent vector storage, automated answer-faithfulness evaluation, and multi-document collections.

## Tech stack

Python · Streamlit · OpenAI Responses API · Sentence Transformers · FAISS · RAG
