"""RAG Help Desk — starter app.

Answers questions using only the documents in docs/, built with real retrieval:

1. Ingest: split each doc into overlapping chunks, embed them with the Gemini
   embedding model, and store the vectors in a local SQLite database.
2. Ask: embed the question, rank chunks by cosine similarity, and send the top
   chunks to the Gemini chat model with a rule to answer only from them.
3. Cite: show the source file and the matched text under each answer.

Without GEMINI_API_KEY the app does not pretend to be smart. It falls back to
a labeled keyword search so the UI still works for demos.
"""
import json
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import requests
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DATA_DIR = BASE_DIR / "data"
DB_FILE = DATA_DIR / "rag.sqlite3"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "questions.jsonl"


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env(BASE_DIR / ".env")

app = Flask(__name__)

# ---- Tunable settings -------------------------------------------------------
CHUNK_SIZE = 420          # target characters per chunk
CHUNK_OVERLAP = 80        # characters shared between neighbor chunks
TOP_K = 4                 # chunks sent to the model
MIN_SCORE = 0.35          # below this, treat the question as not found

DEFAULT_EMBED_MODEL = "gemini-embedding-2"
DEFAULT_CHAT_MODEL = "gemini-3.8-flash"
API_BASE = "https://generativelanguage.googleapis.com/v1beta"

SAMPLE_QUESTIONS = [
    "How do I reset my password?",
    "My printer is not printing. What do I do?",
    "How do I connect to the office Wi-Fi?",
    "How do I set up my email on my phone?",
    "How do I connect to the VPN from home?",
]


def api_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


def embed_model() -> str:
    return os.environ.get("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip() or DEFAULT_EMBED_MODEL


def chat_model() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL


# ---- Gemini API calls -------------------------------------------------------
def embed_texts(texts):
    """Embed a list of texts in one batch. Returns a list of float vectors."""
    key = api_key()
    if not key:
        raise RuntimeError("no-key")

    url = f"{API_BASE}/models/{embed_model()}:batchEmbedContents"
    payload = {
        "requests": [
            {
                "model": f"models/{embed_model()}",
                "content": {"parts": [{"text": text}]},
                "taskType": "RETRIEVAL_DOCUMENT",
            }
            for text in texts
        ]
    }
    response = requests.post(
        url,
        json=payload,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return [item["values"] for item in data["embeddings"]]


def embed_query(text):
    key = api_key()
    if not key:
        raise RuntimeError("no-key")

    url = f"{API_BASE}/models/{embed_model()}:embedContent"
    payload = {
        "model": f"models/{embed_model()}",
        "content": {"parts": [{"text": text}]},
        "taskType": "RETRIEVAL_QUERY",
    }
    response = requests.post(
        url,
        json=payload,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["embedding"]["values"]


def generate_answer(question, chunks):
    key = api_key()
    if not key:
        raise RuntimeError("no-key")

    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[{index}] {chunk['title']} ({chunk['source']})\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    prompt = (
        "You are a friendly IT help desk assistant. Answer the user's question using ONLY "
        "the context below. Keep the answer short and clear. Use simple words. Give numbered "
        "steps when it helps. Cite sources like [1] or [2] in your answer. If the context does "
        "not contain the answer, say: 'I could not find this in the help docs. Please contact "
        "the IT team.' Never invent steps that are not in the context.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer:"
    )

    url = f"{API_BASE}/models/{chat_model()}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 500},
    }
    response = requests.post(
        url,
        json=payload,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


# ---- Document chunking ------------------------------------------------------
def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks that try to break on paragraph lines."""
    text = re.sub(r"[ \t]+", " ", text.strip())
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer to stop at a paragraph break or sentence end in the last part.
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > chunk_size * 0.5:
                end = start + cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_docs():
    docs = []
    if not DOCS_DIR.exists():
        return docs
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        first_line = text.splitlines()[0].lstrip("# ").strip()
        docs.append({"file": path.name, "title": first_line or path.stem, "text": text})
    return docs


# ---- SQLite storage ---------------------------------------------------------
def connect():
    DATA_DIR.mkdir(exist_ok=True)
    connection = sqlite3.connect(DB_FILE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(connection):
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            title TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding TEXT NOT NULL,
            embed_model TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    connection.commit()


def docs_fingerprint(docs):
    """Short fingerprint so the index rebuilds when docs change."""
    import hashlib

    digest = hashlib.sha256()
    for doc in docs:
        digest.update(doc["file"].encode())
        digest.update(doc["text"].encode())
    return digest.hexdigest()[:16]


def index_stats(connection):
    total = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    sources = connection.execute("SELECT COUNT(DISTINCT source) FROM chunks").fetchone()[0]
    row = connection.execute("SELECT value FROM meta WHERE key = 'fingerprint'").fetchone()
    built = connection.execute("SELECT value FROM meta WHERE key = 'built_at'").fetchone()
    model = connection.execute("SELECT value FROM meta WHERE key = 'embed_model'").fetchone()
    return {
        "chunks": total,
        "sources": sources,
        "fingerprint": row["value"] if row else None,
        "built_at": built["value"] if built else None,
        "embed_model": model["value"] if model else None,
    }


def rebuild_index(force=False):
    """Embed all chunks and store them. Skips work when docs have not changed."""
    docs = load_docs()
    connection = connect()
    init_db(connection)

    fingerprint = docs_fingerprint(docs)
    stats = index_stats(connection)
    if (
        not force
        and stats["fingerprint"] == fingerprint
        and stats["embed_model"] == embed_model()
        and stats["chunks"] > 0
    ):
        connection.close()
        return "unchanged"

    chunks = []
    for doc in docs:
        for index, chunk_text in enumerate(split_into_chunks(doc["text"])):
            chunks.append(
                {
                    "source": doc["file"],
                    "title": doc["title"],
                    "chunk_index": index,
                    "text": chunk_text,
                }
            )

    if not chunks:
        connection.close()
        return "no-docs"

    vectors = embed_texts([f"{c['title']}\n{c['text']}" for c in chunks])

    connection.execute("DELETE FROM chunks")
    connection.executemany(
        """
        INSERT INTO chunks (source, title, chunk_index, text, embedding, embed_model)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                chunk["source"],
                chunk["title"],
                chunk["chunk_index"],
                chunk["text"],
                json.dumps(vector),
                embed_model(),
            )
            for chunk, vector in zip(chunks, vectors)
        ],
    )
    now = datetime.now(timezone.utc).isoformat()
    connection.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('fingerprint', ?)", (fingerprint,)
    )
    connection.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('built_at', ?)", (now,)
    )
    connection.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('embed_model', ?)", (embed_model(),)
    )
    connection.commit()
    connection.close()
    return "rebuilt"


# ---- Retrieval --------------------------------------------------------------
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def semantic_search(question, top_k=TOP_K):
    connection = connect()
    init_db(connection)
    query_vector = embed_query(question)
    rows = connection.execute(
        "SELECT source, title, chunk_index, text, embedding FROM chunks"
    ).fetchall()
    connection.close()

    scored = []
    for row in rows:
        score = cosine(query_vector, json.loads(row["embedding"]))
        scored.append(
            {
                "source": row["source"],
                "title": row["title"],
                "chunk_index": row["chunk_index"],
                "text": row["text"],
                "score": round(score, 4),
            }
        )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


# ---- Keyword fallback (used only when there is no API key or the API fails) --
def keyword_search(question, top_k=2):
    words = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}
    docs = load_docs()
    scored = []
    for doc in docs:
        tokens = doc["text"].lower()
        overlap = sum(1 for word in words if word in tokens)
        if overlap:
            scored.append((overlap, doc))
    scored.sort(key=lambda item: item[0], reverse=True)

    results = []
    for _, doc in scored[:top_k]:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", doc["text"]) if b.strip()]
        best = max(blocks[1:] or blocks, key=lambda b: sum(1 for w in words if w in b.lower()))
        results.append(
            {
                "source": doc["file"],
                "title": doc["title"],
                "chunk_index": 0,
                "text": best,
                "score": None,
            }
        )
    return results


def sources_for(chunks):
    seen = set()
    result = []
    for chunk in chunks:
        key = (chunk["source"], chunk["chunk_index"])
        if key in seen:
            continue
        seen.add(key)
        result.append(
            {
                "file": chunk["source"],
                "title": chunk["title"],
                "chunk": chunk["chunk_index"],
                "score": chunk["score"],
                "preview": chunk["text"][:220],
            }
        )
    return result


# ---- Logging ----------------------------------------------------------------
def log_event(event):
    try:
        LOG_DIR.mkdir(exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass


# ---- Routes -----------------------------------------------------------------
@app.route("/")
def index():
    connection = connect()
    init_db(connection)
    stats = index_stats(connection)
    connection.close()
    ready = bool(api_key())
    if ready and stats["fingerprint"] != docs_fingerprint(load_docs()):
        try:
            rebuild_index()
        except Exception as exc:  # keep the page usable if the API fails
            app.logger.warning("Index rebuild failed: %s", exc)
        connection = connect()
        stats = index_stats(connection)
        connection.close()

    return render_template(
        "index.html",
        sample_questions=SAMPLE_QUESTIONS,
        doc_titles=[doc["title"] for doc in load_docs()],
        ai_ready=ready,
        stats=stats,
        embed_model=embed_model(),
        chat_model=chat_model(),
    )


@app.route("/api/status")
def api_status():
    connection = connect()
    init_db(connection)
    stats = index_stats(connection)
    connection.close()
    return jsonify({"ai_ready": bool(api_key()), "stats": stats, "fingerprint": docs_fingerprint(load_docs())})


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    if not api_key():
        return jsonify({"error": "Add GEMINI_API_KEY to .env first. The index needs the embedding model."}), 400
    try:
        result = rebuild_index(force=True)
    except Exception as exc:
        return jsonify({"error": f"Could not build the index: {exc}"}), 502
    connection = connect()
    stats = index_stats(connection)
    connection.close()
    return jsonify({"result": result, "stats": stats})


@app.route("/api/ask", methods=["POST"])
def api_ask():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    if not question:
        return jsonify({"error": "Please type a question."}), 400
    if len(question) > 500:
        return jsonify({"error": "Please keep the question under 500 characters."}), 400

    mode = "rag"
    notice = None

    if not api_key():
        mode = "keyword"
        notice = "No GEMINI_API_KEY set. Showing keyword search only, not the RAG pipeline."
        chunks = keyword_search(question)
        if chunks:
            top = chunks[0]
            answer = (
                f"Closest match from the help docs ({top['title']}):\n\n{top['text']}"
            )
        else:
            chunks = []
            answer = (
                "I could not find this in the help docs. Please contact the IT team.\n\n"
                "Try asking about password reset, printer, Wi-Fi, email, VPN, shared drives, or a slow computer."
            )
        sources = sources_for(chunks)
    else:
        try:
            # Make sure the index matches the current docs.
            rebuild_index()
            chunks = semantic_search(question)
        except Exception as exc:
            app.logger.warning("Retrieval failed: %s", exc)
            return jsonify({"error": "Retrieval is not ready yet. Try again in a moment."}), 502

        strong = [chunk for chunk in chunks if chunk["score"] >= MIN_SCORE]
        if not strong:
            answer = (
                "I could not find this in the help docs. Please contact the IT team.\n\n"
                "The search checked every document in docs/ but nothing was close enough."
            )
            sources = []
        else:
            try:
                answer = generate_answer(question, strong)
                sources = sources_for(strong)
            except Exception as exc:
                app.logger.warning("Answer generation failed: %s", exc)
                mode = "search-only"
                notice = "The AI model could not be reached, so this is the best retrieved text without an AI answer."
                top = strong[0]
                answer = f"Best matching passage ({top['title']}):\n\n{top['text']}"
                sources = sources_for(strong[:1])

    log_event(
        {
            "type": "question",
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "mode": mode,
            "sources": [s["file"] for s in sources],
            "answer": answer[:2000],
        }
    )

    return jsonify({"answer": answer, "sources": sources, "mode": mode, "notice": notice})


@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    payload = request.get_json(silent=True) or {}
    log_event(
        {
            "type": "feedback",
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": str(payload.get("question", ""))[:500],
            "helpful": bool(payload.get("helpful")),
        }
    )
    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
