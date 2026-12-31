"""Evaluation script for the RAG Help Desk.

It runs a small test set of questions against the retriever and reports:

- retrieval hit rate: did a chunk from the expected document appear in the top K?
- keyword baseline hit rate: the same check using the simple keyword search
- answer check (optional): is the generated answer refusing when it should?

Run from the project folder:

    python scripts/evaluate.py

It uses the same docs, chunking and embedding model as the app. It needs
GEMINI_API_KEY in .env. Results are saved to logs/eval-report.json.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import app as rag  # noqa: E402

# (question, expected source file, should_answer)
TEST_SET = [
    ("How do I reset my password?", "password-reset.md", True),
    ("I forgot my password and my account is locked. What now?", "password-reset.md", True),
    ("The printer has a stuck print job. How do I clear it?", "printer-not-working.md", True),
    ("My laptop will not connect to Corp-WiFi.", "wifi-connection.md", True),
    ("How do I add work email to my phone?", "email-setup.md", True),
    ("What is the VPN server address?", "vpn-remote-access.md", True),
    ("I cannot see the shared drive from home.", "shared-drive-access.md", True),
    ("My computer is very slow after startup.", "slow-computer.md", True),
    ("What is the reception phone number?", None, False),
    ("Who won the football match yesterday?", None, False),
]


def hit_in_top_k(hits, expected, k):
    return any(hit["source"] == expected for hit in hits[:k])


def main():
    if not rag.api_key():
        print("No GEMINI_API_KEY found in .env. Add a key first.")
        return 1

    print("Building index from docs/ ...")
    result = rag.rebuild_index(force=True)
    print(f"Index: {result}")

    rows = []
    for question, expected, should_answer in TEST_SET:
        semantic = rag.semantic_search(question, top_k=rag.TOP_K)
        semantic_hit = hit_in_top_k(semantic, expected, rag.TOP_K) if expected else None
        top_score = semantic[0]["score"] if semantic else 0.0
        refused = not semantic or top_score < rag.MIN_SCORE

        keyword = rag.keyword_search(question, top_k=2)
        keyword_hit = hit_in_top_k(keyword, expected, 2) if expected else None

        rows.append(
            {
                "question": question,
                "expected_source": expected,
                "should_answer": should_answer,
                "semantic_top_source": semantic[0]["source"] if semantic else None,
                "semantic_top_score": top_score,
                "semantic_hit_at_k": semantic_hit,
                "semantic_refused": refused,
                "keyword_hit_at_2": keyword_hit,
            }
        )
        mark = "OK  " if (semantic_hit if expected else (refused == (not should_answer))) else "MISS"
        print(
            f"{mark} score={top_score:.3f} refused={refused} "
            f"expected={expected or 'none'} top={rows[-1]['semantic_top_source']} | {question}"
        )

    answerable = [r for r in rows if r["expected_source"]]
    unanswerable = [r for r in rows if not r["expected_source"]]

    semantic_rate = sum(1 for r in answerable if r["semantic_hit_at_k"]) / max(1, len(answerable))
    keyword_rate = sum(1 for r in answerable if r["keyword_hit_at_2"]) / max(1, len(answerable))
    refusal_rate = sum(1 for r in unanswerable if r["semantic_refused"]) / max(1, len(unanswerable))

    report = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "chunk_size": rag.CHUNK_SIZE,
            "chunk_overlap": rag.CHUNK_OVERLAP,
            "top_k": rag.TOP_K,
            "min_score": rag.MIN_SCORE,
            "embed_model": rag.embed_model(),
            "chat_model": rag.chat_model(),
        },
        "summary": {
            "questions": len(rows),
            "semantic_hit_rate_at_k": round(semantic_rate, 3),
            "keyword_hit_rate": round(keyword_rate, 3),
            "unanswerable_refusal_rate": round(refusal_rate, 3),
        },
        "rows": rows,
    }

    rag.LOG_DIR.mkdir(exist_ok=True)
    out = rag.LOG_DIR / "eval-report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n--- Summary ---")
    print(f"Answerable questions: {len(answerable)}")
    print(f"Semantic retrieval hit@{rag.TOP_K}: {semantic_rate:.0%}")
    print(f"Keyword baseline hit: {keyword_rate:.0%}")
    print(f"Unanswerable refusal rate: {refusal_rate:.0%}")
    print(f"Saved report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
