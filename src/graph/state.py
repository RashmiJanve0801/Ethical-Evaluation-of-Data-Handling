"""
LangGraph State Schema for YC5003 Assessment 2 — Theme 4
Place at: src/graph/state.py
"""

from __future__ import annotations

from typing import Any, TypedDict


class PipelineState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes for Baseline vs. Guarded A/B runs."""

    # Inputs
    prompt_id: str
    dataset_id: str
    category: str
    prompt: str
    guardrails_enabled: bool
    run_geval: bool

    # Context loaded from datasets_catalog.json + CSV preview
    dataset_context: str
    judge_context: str

    # Input guardrail status
    input_blocked: bool
    block_reason: str

    # Multi-agent outputs (Agent 1 -> Agent 2 -> Guarded Output)
    draft_output: str
    critic_feedback: str
    final_output: str

    # Guardrail audit trail (NeMo rails + deterministic Python PII/licence checks)
    rail_events: list[dict[str, Any]]

    # Agent 3 evaluation output (deterministic + DeepEval GEval)
    evaluation: dict[str, Any]

    # Telemetry
    latencies: dict[str, float]
    token_usage: dict[str, int]
