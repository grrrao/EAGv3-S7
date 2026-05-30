"""Bridge to llm_gatewayV7.

V7 is V3 plus a single new endpoint, `POST /v1/embed`. The session-version
mapping (V7 for Session 7) lets us evolve the gateway forward without
touching prior versions. V3 remains available for Session 6 agents.

Auto-starts the gateway on port 8107 if it is not already up, then
re-exports the V7 `LLM` client and a module-level `embed()` helper. Every
layer in this agent imports from here so the boot logic lives in one place.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

GATEWAY_V7_DIR = Path(__file__).resolve().parent / "llm_gatewayV7"
GATEWAY_URL = "http://localhost:8107"


def _is_up() -> bool:
    try:
        httpx.get(f"{GATEWAY_URL}/v1/routers", timeout=2.0)
        return True
    except Exception:
        return False


def ensure_gateway() -> None:
    """Start V7 if it is not already running. Idempotent."""
    if _is_up():
        return
    if not GATEWAY_V7_DIR.exists():
        raise RuntimeError(
            f"Gateway V7 directory not found at {GATEWAY_V7_DIR}. "
            "Build llm_gatewayV7 (Session 7 prerequisite) before running S7 code."
        )
    print(f"[gateway] launching llm_gatewayV7 from {GATEWAY_V7_DIR}")
    subprocess.Popen(
        ["uv", "run", "main.py"],
        cwd=str(GATEWAY_V7_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Cold start on cloud-synced storage (e.g. OneDrive) can take 60-70s the
    # first time because the .venv files (pydantic, fastapi, …) are hydrated
    # from the cloud on first access. Importing main alone is ~12s warm and
    # much longer cold, so the old 45s budget failed before uvicorn bound and
    # left an orphan that came up moments later. Wait up to 180s, overridable.
    timeout_s = int(os.getenv("GATEWAY_START_TIMEOUT_SECS", "180"))
    for i in range(timeout_s):
        time.sleep(1)
        if _is_up():
            print(f"[gateway] up on {GATEWAY_URL} (after ~{i + 1}s)")
            return
    raise RuntimeError(
        f"Gateway V7 failed to start within {timeout_s}s. Check {GATEWAY_V7_DIR}"
    )


# Load V7's client.py without polluting sys.path. The gateway dir has its
# own `schemas.py`, which would shadow ours if we put it on the path.
import importlib.util as _importlib_util

_client_path = GATEWAY_V7_DIR / "client.py"
if _client_path.exists():
    _spec = _importlib_util.spec_from_file_location("llm_gatewayV7_client", _client_path)
    _mod = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)

    _BaseLLM = _mod.LLM

    # The gateway occasionally returns a transient 5xx/429 when its upstream
    # provider rate-limits or cold-starts. A single such blip used to crash
    # perception.observe / decision.next_step mid-run and destroy the trace.
    # Wrap chat() with a short exponential backoff so transient failures are
    # retried instead of propagated. embed() already degrades gracefully
    # (callers treat a failed embed as "no vector"), so it is left untouched.
    _RETRYABLE_STATUS = {429, 500, 502, 503, 504}

    # Retry transient 5xx/429 with a short backoff. Tuned for a PAID Gemini
    # tier where rate-limit 503s are rare, so the goal is just to absorb the
    # occasional blip without slowing the common (success) path. Override the
    # backoff base with GATEWAY_RETRY_BASE_SECS (e.g. raise it on a free tier).
    _MAX_ATTEMPTS = 4
    _RETRY_BASE_SECS = float(os.getenv("GATEWAY_RETRY_BASE_SECS", "1"))

    class LLM(_BaseLLM):  # type: ignore[valid-type,misc]
        def chat(self, *args, **kwargs):
            last_exc: Exception | None = None
            for attempt in range(_MAX_ATTEMPTS):
                try:
                    return super().chat(*args, **kwargs)
                except httpx.HTTPStatusError as e:
                    status = e.response.status_code if e.response is not None else None
                    if status in _RETRYABLE_STATUS and attempt < _MAX_ATTEMPTS - 1:
                        wait = _RETRY_BASE_SECS * (attempt + 1)  # 1s, 2s, 3s
                        print(f"[gateway] chat {status}; retry {attempt + 1}/{_MAX_ATTEMPTS - 1} in {wait:g}s")
                        last_exc = e
                        time.sleep(wait)
                        continue
                    raise
            assert last_exc is not None
            raise last_exc
else:
    LLM = None  # populated once V7 is built; importers should ensure_gateway() first


def embed(text: str, task_type: str = "retrieval_document") -> dict:
    """Compute an embedding for `text` via the gateway's V7 embed endpoint.

    Returns the full response dict: `{embedding, dim, model, provider,
    latency_ms, ...}`. The chosen embedding model is fixed at the gateway
    level. Changing it invalidates every FAISS index built against the old
    vectors, so callers should treat the model as a project-level constant.
    """
    ensure_gateway()
    if LLM is None:
        raise RuntimeError(
            "Gateway V7 client unavailable. Confirm llm_gatewayV7/client.py exists."
        )
    return LLM().embed(text, task_type=task_type)


__all__ = ["ensure_gateway", "LLM", "GATEWAY_URL", "GATEWAY_V7_DIR", "embed"]
