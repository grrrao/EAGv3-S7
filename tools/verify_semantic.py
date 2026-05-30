"""Prove the semantic-recall queries really are semantic.

For each query flagged kind=="semantic", grep the raw corpus text for the
query's content words. A true semantic-recall query has its key words absent
from (or rare in) the corpus, so keyword search alone cannot answer it — only
the dense vector path can. Prints a per-word hit count across all PDFs' text.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcp_server import _read_pdf  # noqa: E402
from tools.custom_queries import QUERIES  # noqa: E402

STOP = {"these", "the", "a", "an", "of", "to", "and", "or", "in", "on", "for",
        "how", "do", "does", "can", "you", "with", "only", "its", "they",
        "what", "are", "is", "make", "use", "run", "very", "across", "while",
        "into", "that", "this", "their", "them", "should", "according"}


def words(q: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z]+", q.lower())
            if w not in STOP and len(w) > 3]


def main() -> None:
    corpus_text = ""
    for pdf in sorted((ROOT / "sandbox" / "corpus").glob("*.pdf")):
        text, _ = _read_pdf(f"corpus/{pdf.name}")
        corpus_text += "\n" + text.lower()

    for q in QUERIES:
        if q["kind"] != "semantic":
            continue
        print(f"\n=== {q['id']} (semantic) ===")
        print(f"query: {q['query']}")
        for w in words(q["query"]):
            n = corpus_text.count(w)
            flag = "  <-- absent/rare (semantic gap)" if n <= 3 else ""
            print(f"  {w:14s} {n:5d}{flag}")


if __name__ == "__main__":
    main()
