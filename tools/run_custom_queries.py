"""Run the five custom queries twice each: with the indexed corpus, and with
a cleared state/ (no corpus). Saves paired traces under traces/.

    uv run tools/run_custom_queries.py            # both phases
    uv run tools/run_custom_queries.py --with     # only the with-corpus phase
    uv run tools/run_custom_queries.py --nocorpus # only the no-corpus phase

The no-corpus phase backs up state/ to state_backup/, wipes it, runs the
queries (so search_knowledge finds nothing and the agent cannot answer from
the corpus), then restores the backup so the index is never lost.
"""
from __future__ import annotations

import asyncio
import io
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent7  # noqa: E402
import memory  # noqa: E402
from tools.custom_queries import QUERIES as _ALL_QUERIES  # noqa: E402

# Optional --only C3,C5 filter.
if "--only" in sys.argv:
    wanted = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    QUERIES = [q for q in _ALL_QUERIES if q["id"] in wanted]
else:
    QUERIES = _ALL_QUERIES

TRACES = ROOT / "traces"
STATE = ROOT / "state"
BACKUP = ROOT / "state_backup"


def run_one(label: str, query: str) -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        asyncio.run(agent7.run(query))
    out = buf.getvalue()
    dest = TRACES / f"{label}.txt"
    dest.write_text(out)
    # echo a short tail so the operator sees progress
    final = [l for l in out.splitlines() if l.startswith("FINAL")]
    print(f"  saved {dest.name} ({len(out)} bytes)  {final[0][:90] if final else ''}")


def phase_with() -> None:
    print("[phase] WITH corpus")
    for q in QUERIES:
        print(f"- {q['id']} ({q['kind']})")
        run_one(f"custom_{q['id']}_withcorpus", q["query"])


def phase_nocorpus() -> None:
    print("[phase] NO corpus (state/ cleared)")
    if STATE.exists():
        if BACKUP.exists():
            shutil.rmtree(BACKUP)
        shutil.copytree(STATE, BACKUP)
        print(f"  backed up state/ -> {BACKUP.name}/")
    try:
        memory.clear()
        for q in QUERIES:
            print(f"- {q['id']} ({q['kind']})")
            run_one(f"custom_{q['id']}_nocorpus", q["query"])
    finally:
        if BACKUP.exists():
            if STATE.exists():
                shutil.rmtree(STATE)
            shutil.copytree(BACKUP, STATE)
            print(f"  restored state/ from {BACKUP.name}/")


def main() -> None:
    TRACES.mkdir(exist_ok=True)
    do_with = "--nocorpus" not in sys.argv
    do_no = "--with" not in sys.argv
    if do_with:
        phase_with()
    if do_no:
        phase_nocorpus()
    print("\nDone. Traces in traces/.")


if __name__ == "__main__":
    main()
