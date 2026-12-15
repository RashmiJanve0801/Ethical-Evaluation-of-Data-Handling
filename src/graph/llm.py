"""
Centralized Gemini LLM Registry & Client Configuration (YC5003 Theme 4).

Single source of truth for all active Google Gemini API model IDs used across:
  - Agent 1 (Generator) & Agent 2 (Scientific Critic) via OpenAI-compatible SDK
  - NVIDIA NeMo Guardrails (config/guardrails/config.yml)
  - Agent 3 (DeepEval GEval Semantic Judge)

Note on Deprecations (as of November 2026):
  - `gemini-2.5-flash` and `gemini-2.5-pro` are deprecated and restricted to
    legacy accounts; newer API keys receive HTTP 404 NOT_FOUND.
  - Official replacements: `gemini-3.5-flash-lite` (for 2.5 Flash) and
    `gemini-3.8-flash` (for 2.5 Pro).

Override any default via environment variables in `.env`:
  AGENT_MODEL=gemini-3.5-flash-lite
  GUARDRAIL_MODEL=gemini-3.5-flash-lite
  JUDGE_MODEL=gemini-3.5-flash-lite

Run directly to inspect registered models (or add `--live` to query your API key):
  python -m src.graph.llm
  python -m src.graph.llm --live
"""

from __future__ import annotations

import argparse
import os
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Endpoint & Active Default Model Selection (overridable via .env)
# ---------------------------------------------------------------------------

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Primary defaults used by workflow.py, agents, and run_experiments.py
DEFAULT_AGENT_MODEL: str = os.getenv("AGENT_MODEL", "gemini-3.5-flash-lite")
DEFAULT_GUARDRAIL_MODEL: str = os.getenv("GUARDRAIL_MODEL", DEFAULT_AGENT_MODEL)
DEFAULT_JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "gemini-3.5-flash-lite")

# Ordered fallback lists when a model experiences transient 503 high-demand spikes
AGENT_FALLBACK_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.6-flash",
]

JUDGE_FALLBACK_MODELS: list[str] = [
    "gemini-3.8-flash",
    "gemini-4-argon",
    "gemini-3.6-flash",
]


# ---------------------------------------------------------------------------
# Full Registry of Active Google Gemini Models (OpenAI-Compatible Endpoint)
# Reference: https://aistudio.google.com/docs/models
# ---------------------------------------------------------------------------

AVAILABLE_GEMINI_MODELS: dict[str, dict[str, str]] = {
    # --- High-Throughput / Low-Latency Flash-Lite Tier (Best for Agents 1–2 & Guardrails) ---
    "gemini-3.5-flash-lite": {
        "family": "Gemini 3.5",
        "tier": "Flash-Lite (Fast / Low-Cost)",
        "recommended_role": "Agents 1–2 (Generator & Critic) and NeMo Guardrails (Default)",
        "status": "active",
        "notes": "Official replacement for deprecated gemini-2.5-flash; optimized for high-volume agentic workflows.",
    },
    "gemini-2.5-flash-lite": {
        "family": "Gemini 2.5",
        "tier": "Flash-Lite (Budget / Stable)",
        "recommended_role": "Agents 1–2 & Guardrails fallback",
        "status": "active",
        "notes": "Not deprecated; reliable fallback if Gemini 3.x endpoints experience temporary 503 spikes.",
    },
    # --- Mid-to-High Intelligence Flash Tier ---
    "gemini-3.6-flash": {
        "family": "Gemini 3.6",
        "tier": "Flash (Balanced)",
        "recommended_role": "Agents 1–2 or lightweight Judge alternative",
        "status": "active",
        "notes": "Active replacement for deprecated gemini-3.5-flash.",
    },
    "gemini-3.8-flash": {
        "family": "Gemini 3.8",
        "tier": "Flash (High Intelligence)",
        "recommended_role": "Agent 3 DeepEval GEval Judge (Default)",
        "status": "active",
        "notes": "Official replacement for deprecated gemini-2.5-pro; strong reasoning at Flash cost.",
    },
    # --- Gemini 4 Frontier Reasoning Tier (Optional Stronger Judge / Ablations) ---
    "gemini-4-argon": {
        "family": "Gemini 4",
        "tier": "Efficient Frontier Reasoning",
        "recommended_role": "Agent 3 Judge (stronger Gemini 4 option)",
        "status": "active",
        "notes": "Efficient Gemini 4 reasoning model with 1M context window.",
    },
    "gemini-4-hydrogen": {
        "family": "Gemini 4",
        "tier": "General Coding & Agentic",
        "recommended_role": "Agent 1–2 or Judge (Gemini 4 general option)",
        "status": "active",
        "notes": "Fast general-purpose Gemini 4 model for coding and agentic workflows.",
    },
    "gemini-4-neon": {
        "family": "Gemini 4",
        "tier": "Fast Frontier",
        "recommended_role": "Agent 3 Judge (high-capability option)",
        "status": "active",
        "notes": "Frontier-level intelligence with fast end-to-end completion.",
    },
    "gemini-4-carbon": {
        "family": "Gemini 4",
        "tier": "Flagship Reasoning",
        "recommended_role": "Agent 3 Judge (maximum reasoning option)",
        "status": "active",
        "notes": "Strongest Gemini 4 reasoning model for complex scientific evaluation.",
    },
    # --- Preview Models ---
    "gemini-3.1-pro-preview": {
        "family": "Gemini 3.1",
        "tier": "Pro (Preview)",
        "recommended_role": "Optional preview benchmark",
        "status": "preview",
        "notes": "Use exact '-preview' suffix (bare 'gemini-3.1-pro' returns 404).",
    },
    "gemini-3-flash-preview": {
        "family": "Gemini 3",
        "tier": "Flash (Preview)",
        "recommended_role": "Optional preview benchmark",
        "status": "preview",
        "notes": "Preview endpoint; prefer stable gemini-3.5-flash-lite or gemini-3.8-flash for experiments.",
    },
}

DEPRECATED_GEMINI_MODELS: dict[str, str] = {
    "gemini-2.5-flash": "Deprecated (404 on newer API keys) -> use 'gemini-3.5-flash-lite'",
    "gemini-2.5-pro": "Deprecated (404 on newer API keys) -> use 'gemini-3.8-flash'",
    "gemini-3.5-flash": "Deprecated -> use 'gemini-3.6-flash' or 'gemini-3.8-flash'",
}


# ---------------------------------------------------------------------------
# Client & Model Discovery Helpers
# ---------------------------------------------------------------------------

def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY (or fallback GOOGLE_API_KEY) from environment."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Missing Gemini API key. Set GEMINI_API_KEY in your environment or .env file."
        )
    return api_key


def get_gemini_openai_client(api_key: str | None = None) -> Any:
    """Create an OpenAI SDK client pointed at Google Gemini's OpenAI-compatible endpoint."""
    if OpenAI is None:
        raise ImportError(
            "The 'openai' package is required. Install with: pip install openai"
        )
    resolved_key = api_key or get_gemini_api_key()
    return OpenAI(api_key=resolved_key, base_url=GEMINI_OPENAI_BASE_URL)


def list_registered_models(include_preview: bool = False) -> list[str]:
    """Return the list of active Gemini model IDs registered in this project."""
    return [
        model_id
        for model_id, meta in AVAILABLE_GEMINI_MODELS.items()
        if include_preview or meta["status"] == "active"
    ]


def list_live_api_models(api_key: str | None = None) -> list[str]:
    """Query Google's OpenAI-compatible /models endpoint using the configured API key."""
    client = get_gemini_openai_client(api_key=api_key)
    response = client.models.list()
    return sorted(m.id for m in response.data)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Gemini models configured for YC5003 Theme 4."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Query Google's API with GEMINI_API_KEY to list models enabled on your account.",
    )
    args = parser.parse_args()

    print("=== Current Pipeline Defaults ===")
    print(f"  Agents 1–2 (Generator & Critic) : {DEFAULT_AGENT_MODEL}")
    print(f"  NeMo Guardrails                 : {DEFAULT_GUARDRAIL_MODEL}")
    print(f"  Agent 3 (DeepEval GEval Judge)  : {DEFAULT_JUDGE_MODEL}")
    print(f"  OpenAI-Compatible Base URL      : {GEMINI_OPENAI_BASE_URL}\n")

    print("=== Registered Active Gemini Models ===")
    for model_id, meta in AVAILABLE_GEMINI_MODELS.items():
        print(f"  - {model_id:24s} | {meta['status']:7s} | {meta['recommended_role']}")

    if args.live:
        print("\n=== Live Models Available on Your GEMINI_API_KEY ===")
        for mid in list_live_api_models():
            print(f"  - {mid}")


if __name__ == "__main__":
    main()
