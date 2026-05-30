"""Architectural gate (S7): Perception must be tool-blind.

The assignment's grep test: zero MCP tool names may appear inside
perception.SYSTEM. Tool-selection vocabulary lives in Decision's SYSTEM and
in each tool's docstring — never in Perception. Run before every submission.

    uv run tools/check_perception_grep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import perception  # noqa: E402

# Every MCP tool name exposed by mcp_server.py.
TOOL_NAMES = [
    "web_search", "fetch_url", "get_time", "currency_convert",
    "read_file", "list_dir", "create_file", "update_file", "edit_file",
    "index_document", "index_pdf", "search_knowledge",
]


def main() -> int:
    system = perception.SYSTEM
    hits = [name for name in TOOL_NAMES if name in system]
    if hits:
        print("FAIL: Perception.SYSTEM mentions MCP tool names:", hits)
        print("Move this guidance into Decision.SYSTEM or the tool docstring.")
        return 1
    print(f"PASS: Perception.SYSTEM is tool-blind ({len(TOOL_NAMES)} tool names checked, 0 found).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
