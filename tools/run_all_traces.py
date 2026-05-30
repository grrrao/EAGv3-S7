"""Run every base use-case as a real `agent7.py` subprocess and capture the
FULL terminal output (stdout + stderr combined) to traces/full_<label>.txt.

Unlike run_base_traces.py (which uses redirect_stdout and therefore only keeps
agent7's own prints), this spawns the actual CLI the way you would in a
terminal, so the trace includes the MCP server's INFO lines, crawl4ai's
[FETCH]/[SCRAPE] banners, and gateway logs — exactly what you see live.

State on disk persists across the separate processes, so the ordered sequence
(C_run1 -> C_run2, F_run1 -> F_run2, then G/H over the indexed papers) works.

    uv run tools/run_all_traces.py                 # all 8, fresh state
    uv run tools/run_all_traces.py --only B,E,H    # subset, keeps state
    uv run tools/run_all_traces.py --keep-state    # all 8, don't clear first

Run it in YOUR terminal (where the gateway has network), not inside a sandbox.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import memory  # noqa: E402
from tools.run_base_traces import STEPS  # (label, bound, query)  # noqa: E402

TRACES = ROOT / "traces"


def main() -> None:
    TRACES.mkdir(exist_ok=True)
    args = sys.argv[1:]
    only = None
    if "--only" in args:
        only = set(args[args.index("--only") + 1].split(","))

    if "--keep-state" not in args and only is None:
        bak = ROOT / "state_base_prev"
        st = ROOT / "state"
        if st.exists():
            if bak.exists():
                shutil.rmtree(bak)
            shutil.copytree(st, bak)
            print(f"[backup] state/ -> {bak.name}/")
        memory.clear()
        print("[reset] cleared state/ for a fresh sequence")

    steps = [s for s in STEPS if only is None or s[0] in only]
    summary = []
    for label, bound, query in steps:
        dest = TRACES / f"full_{label}.txt"
        print(f"\n{'#' * 78}\n# {label} (bound {bound})  ->  {dest.name}\n{'#' * 78}")
        captured: list[str] = []
        with open(dest, "w") as f:
            f.write(f"LABEL: {label}\nBOUND: {bound}\nQUERY: {query}\n\n")
            f.flush()
            proc = subprocess.Popen(
                ["uv", "run", "agent7.py", query],
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,   # merge stderr into the same stream
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:        # tee: console + file, live
                sys.stdout.write(line)
                f.write(line)
                captured.append(line)
            proc.wait()

        text = "".join(captured)
        iters = len(re.findall(r"─── iter \d+", text))
        got_final = "FINAL" in text
        if proc.returncode != 0 or not got_final:
            status = "FAIL"
        elif iters <= bound:
            status = "OK"
        else:
            status = "OVER"
        print(f"  exit={proc.returncode}  iters={iters}  bound={bound}  [{status}]  saved {dest}")
        summary.append((label, iters, bound, status))

    print(f"\n{'=' * 30} ITERATION-BOUND SUMMARY {'=' * 30}")
    print(f"  {'case':8s} {'iters':>5s}  {'bound':>5s}  status")
    for label, iters, bound, status in summary:
        shown = "  -" if iters == 0 and status == "FAIL" else f"{iters:5d}"
        print(f"  {label:8s} {shown}  {bound:5d}  {status}")
    bad = [s[0] for s in summary if s[3] in ("OVER", "FAIL")]
    print("\n  All cases within bounds. ✓" if not bad else f"\n  Needs attention: {bad}")


if __name__ == "__main__":
    main()
