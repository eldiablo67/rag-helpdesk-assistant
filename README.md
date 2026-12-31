# RAG Help Desk

A retrieval-augmented generation (RAG) help desk assistant. It answers IT support questions from my own help docs by meaning, not just keywords.

## What makes it RAG (not just a chatbot)

1. **Chunk** — each help doc is split into overlapping pieces so each piece fits in the model's context and stays focused.
2. **Embed** — every chunk is turned into a vector with the Gemini embedding model and stored in a local SQLite database.
3. **Retrieve** — a question is embedded the same way and the top 4 chunks are picked by cosine similarity.
4. **Generate** — the top chunks go to the Gemini chat model with a rule: answer only from these chunks, cite `[1]`, `[2]`, and say "I could not find this" when the chunks are not enough.
5. **Cite** — the UI shows each source file, its similarity score, and the exact retrieved chunks so the answer can be checked.

Without `GEMINI_API_KEY`, the app falls back to a clearly labeled keyword search so the UI still works.

## Features

- Chat UI with welcome cards and follow-up chips
- RAG pipeline: chunking, embeddings, SQLite vector store, cosine similarity, cited answers
- "Show retrieved chunks" panel under each answer with scores
- Index stats and a **Rebuild index** button
- Automatic re-index when docs change (fingerprint check)
- Helpful / Not helpful feedback and question logging
- Evaluation script (`scripts/evaluate.py`) that measures retrieval hit rate vs a keyword baseline and refusal on unanswerable questions

## Quick start

```bash
cd rag-helpdesk

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac or Linux:
source .venv/bin/activate

pip install -r requirements.txt

# Copy .env.example to .env and paste your key
# Free key: https://aistudio.google.com/apikey

python app.py
```

Open http://localhost:5000.

Open the page once with a key set. The app builds the index automatically (it embeds the chunks on first load), or click **Rebuild index** in the sidebar.

## Run the evaluation

```bash
python scripts/evaluate.py
```

The script runs 10 questions (8 answerable, 2 not in the docs), compares semantic retrieval with the keyword baseline, and writes `logs/eval-report.json`.

## Settings

Change these at the top of `app.py`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `CHUNK_SIZE` | 420 | target characters per chunk |
| `CHUNK_OVERLAP` | 80 | shared characters between chunks |
| `TOP_K` | 4 | chunks sent to the model |
| `MIN_SCORE` | 0.35 | below this the app refuses to answer |

Change the models in `.env`:

- `GEMINI_MODEL` (chat) — default `gemini-3.8-flash`
- `GEMINI_EMBED_MODEL` — default `gemini-embedding-2`

## Project files

- `app.py` — Flask server, chunking, embeddings, SQLite store, retrieval, answer generation, logging
- `scripts/evaluate.py` — retrieval evaluation vs keyword baseline
- `docs/` — the help documents
- `templates/index.html` — chat page
- `static/styles.css` — page styles
- `static/app.js` — chat logic and sources panel

## How to talk about this on your resume

- Built a RAG help-desk assistant with Python, Flask, SQLite and the Gemini API: chunking, embeddings, vector search and grounded answer generation with citations.
- Designed the retrieval pipeline (overlapping chunks, cosine similarity, score threshold) and added a retrieval evaluation script measuring hit rate against a keyword baseline.
- Added source previews with similarity scores under each answer so users can verify the source and reduce hallucination risk.
- Added an automatic index refresh via a docs fingerprint, a rebuild endpoint, feedback logging and a labeled keyword fallback.
