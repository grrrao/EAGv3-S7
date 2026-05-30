"""Index the full 52-PDF corpus into Memory/FAISS once.

Builds the persistent knowledge base the custom RAG queries search. Uses the
exact same machinery as the index_pdf MCP tool (pypdf -> sliding-window
chunks -> add_fact -> FAISS), just driven in bulk outside the agent loop so
we don't spend agent iterations on ingestion.

    uv run tools/index_corpus.py            # index everything
    uv run tools/index_corpus.py --reset    # wipe state/ first
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import memory  # noqa: E402
from mcp_server import _chunk_text, _read_pdf  # noqa: E402

CORPUS = ROOT / "sandbox" / "corpus"


def main() -> int:
    if "--reset" in sys.argv:
        memory.clear()
        print("[reset] wiped state/")

    pdfs = sorted(CORPUS.glob("*.pdf"))
    if not pdfs:
        print("No PDFs in sandbox/corpus/. Run tools/fetch_corpus.py first.")
        return 1

    run_id = "corpus-index"
    total_chunks = 0
    t0 = time.time()
    for n, pdf in enumerate(pdfs, 1):
        rel = f"corpus/{pdf.name}"
        text, source = _read_pdf(rel)
        chunks = _chunk_text(text)
        for i, chunk in enumerate(chunks):
            preview = chunk[:120].replace("\n", " ")
            memory.add_fact(
                descriptor=f"[{source} chunk {i+1}/{len(chunks)}] {preview}",
                value={"chunk": chunk, "chunk_index": i,
                       "total_chunks": len(chunks), "source": source},
                source=source,
                run_id=run_id,
            )
        total_chunks += len(chunks)
        print(f"  [{n:2d}/{len(pdfs)}] {pdf.name}: {len(chunks)} chunks "
              f"(running total {total_chunks})")

    dt = time.time() - t0
    print(f"\nIndexed {len(pdfs)} PDFs -> {total_chunks} chunks in {dt:.0f}s.")
    print(f"State on disk: {ROOT/'state'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
