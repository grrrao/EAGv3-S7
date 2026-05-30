"""Run the eight base queries (A-H) verbatim and capture their traces.

Each query is run in its own agent process (so C-run2 / F-run2 exercise the
"fresh process, persisted state" path the assignment requires). State builds
up cumulatively across the sequence, exactly as the session's worked traces
assume, so the run starts from a CLEARED state/.

    uv run tools/run_base_traces.py                 # all eight, fresh state
    uv run tools/run_base_traces.py --only E,F,G,H  # subset (keeps state)
    uv run tools/run_base_traces.py --keep-state    # don't clear first

Bounds are the per-query iteration ceilings named in the session doc. The
runner counts "iter N" banners in each trace and flags any that exceed bound.
A backup of the current state/ is taken before clearing; restore the 52-PDF
corpus afterwards with:  rm -rf state && cp -R state_safe state
"""
from __future__ import annotations

import asyncio
import io
import re
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent7  # noqa: E402
import memory  # noqa: E402

TRACES = ROOT / "traces"
STATE = ROOT / "state"

# (label, bound, query) — query text is VERBATIM from the session doc.
STEPS = [
    ("A", 3,
     "Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his "
     "birth date, death date, and three key contributions to information theory."),
    ("B", 8,
     "Find 3 family-friendly things to do in Tokyo this weekend. Check "
     "Saturday's weather forecast there and tell me which one is most appropriate."),
    ("C_run1", 4,
     "My mom's birthday is 15 May 2026. Remember that and create reminders "
     "for two weeks before and on the day."),
    ("C_run2", 3,
     "When is mom's birthday?"),
    ("D", 6,
     "Search for \"Python asyncio best practices\", read the top 3 results, "
     "and give me a short numbered list of the advice they agree on."),
    ("E", 5,
     "Index the file papers/attention.md and tell me what the three key "
     "contributions of the Transformer architecture are according to this paper."),
    ("F_run1", 11,
     "Index every .md file under papers/. Confirm how many chunks were "
     "indexed in total."),
    ("F_run2", 3,
     "Across the papers I have indexed, what do they say about "
     "chain-of-thought reasoning?"),
    ("G", 4,
     "Across these papers, how do they handle the credit assignment problem?"),
    ("H", 3,
     "Compare how the ReAct paper and the Chain-of-Thought paper differ in "
     "their treatment of intermediate reasoning."),
]


def run_one(label: str, query: str) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        asyncio.run(agent7.run(query))
    out = buf.getvalue()
    (TRACES / f"base_{label}.txt").write_text(out)
    iters = len(re.findall(r"─── iter \d+", out))
    final = next((l for l in out.splitlines() if l.startswith("FINAL")), "")
    return iters, final


def main() -> None:
    TRACES.mkdir(exist_ok=True)
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))

    if "--keep-state" not in sys.argv and only is None:
        bak = ROOT / "state_base_prev"
        if STATE.exists():
            if bak.exists():
                shutil.rmtree(bak)
            shutil.copytree(STATE, bak)
            print(f"[backup] state/ -> {bak.name}/")
        memory.clear()
        print("[reset] cleared state/ for a fresh base-trace sequence")

    steps = [s for s in STEPS if only is None or s[0] in only]
    results = []
    for label, bound, query in steps:
        print(f"\n=== {label} (bound {bound}) ===\n{query}")
        try:
            iters, final = run_one(label, query)
        except Exception as e:
            # One query failing (e.g. a web fetch timing out) must NOT abort
            # the rest of the sequence. Record it and move on.
            import traceback
            (TRACES / f"base_{label}.txt").write_text(
                f"QUERY: {query}\n\nFAILED: {e!r}\n\n{traceback.format_exc()}"
            )
            print(f"  FAILED: {e!r} — continuing to next query")
            results.append((label, -1, bound, "FAIL"))
            continue
        ok = "OK" if iters <= bound else "OVER"
        print(f"  iters={iters} bound={bound} [{ok}]  {final[:80]}")
        results.append((label, iters, bound, ok))

    print("\n================ BASE TRACE SUMMARY ================")
    for label, iters, bound, ok in results:
        shown = "  -" if iters < 0 else f"{iters:2d}"
        print(f"  {label:8s} iters={shown}  bound={bound:2d}  {ok}")
    bad = [r[0] for r in results if r[3] in ("OVER", "FAIL")]
    print("All within bounds." if not bad else f"Needs attention: {bad}")


if __name__ == "__main__":
    main()
