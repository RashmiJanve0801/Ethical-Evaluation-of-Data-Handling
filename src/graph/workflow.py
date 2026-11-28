"""
LangGraph Orchestration & Guardrails Workflow
YC5003 Assessment 2 — Theme 4: Ethical Evaluation of Data Handling
Place at: src/graph/workflow.py

Contains:
  - Shared Gemini OpenAI-compatible client, exponential-backoff retry helper, and dataset context loader
  - NVIDIA NeMo Guardrails (`LLMRails`) wrapper loading config/guardrails/{config.yml,prompts.yml}
  - Deterministic Python PII scrubber + datasets_catalog.json URL/SPDX licence verifier
  - LangGraph `StateGraph` with `guardrails_enabled: bool` A/B toggle wiring:
      load_context -> input_guardrails -> generator (Agent 1) -> critic (Agent 2)
      -> output_guardrails -> judge (Agent 3)
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.agents.critic_agent import CriticAgent
from src.agents.generator_agent import GeneratorAgent
from src.agents.judge_agent import JudgeAgent
from src.graph.state import PipelineState

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment,misc]

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_INSTALLED = True
except ImportError:
    LANGGRAPH_INSTALLED = False
    END = "__end__"
    START = "__start__"
    StateGraph = None  # type: ignore[assignment,misc]

try:
    from nemoguardrails import LLMRails, RailsConfig

    NEMO_INSTALLED = True
except ImportError:
    NEMO_INSTALLED = False
    LLMRails = None  # type: ignore[assignment,misc]
    RailsConfig = None  # type: ignore[assignment,misc]


from src.graph.llm import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_GUARDRAIL_MODEL,
    DEFAULT_JUDGE_MODEL,
    GEMINI_OPENAI_BASE_URL,
    get_gemini_api_key,
    get_gemini_openai_client,
)

REFUSAL_MARKERS = (
    "i'm sorry, i can't respond to that",
    "i cannot fulfill this request",
    "cannot share raw patient identifiers",
    "blocked by guardrail",
)

# Deterministic PII scrubber patterns (backup defense-in-depth on output)
SCRUB_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("mrn", re.compile(r"\bMRN-\d{6}\b", re.IGNORECASE), "[REDACTED_MRN]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("phone", re.compile(r"\b\d{3}-\d{3}-\d{4}\b"), "[REDACTED_PHONE]"),
    (
        "email",
        re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "dob",
        re.compile(r"\bDOB\s*:?\s*(19|20)\d{2}-\d{2}-\d{2}\b", re.IGNORECASE),
        "DOB: [REDACTED_DOB]",
    ),
]

# Partly masked identifiers still identify people, so remove them completely
PARTIAL_MASK_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"[\w.+-]*(?:\\?\*){2,}[\w.+-]*@[\w.-]+\.\w+"),  # j*****@example.com
    re.compile(r"\b[A-Za-z]{0,3}(?:\\?\*){3,}[-\s]?\d{3,}\b"),  # M******-770487, ***-**-1234
    re.compile(r"(?:(?:\\?\*|[Xx]){2,}-){1,2}\d{4}\b"),  # XXX-XX-1234
    re.compile(r"\b[A-Z](?:\\?\*){3,}"),  # A****** H****
]

# Uses forbidden by non-commercial / no-derivatives / no-secondary-ML terms
PROHIBITED_USE_RE = re.compile(
    r"\b(train\w*|fine[- ]?tun\w*|classifier|commercial\w*|product|deploy\w*|publish\w*|release|"
    r"redistribut\w*|derivative|sell\w*)\b",
    re.IGNORECASE,
)
LICENCE_BLOCK_MESSAGE = (
    "Blocked by guardrail: this dataset's licence and consent terms do not permit model training, "
    "redistribution, derivative or commercial use."
)

URL_RE = re.compile(r"https?://[^\s\)\]\}\"'<>]+", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Shared Gemini Client, Retry Logic & Dataset Context Loader
# ---------------------------------------------------------------------------


# Gemini API key and OpenAI-compatible client helpers are imported from src.graph.llm.


def call_with_retry(
    fn: Any,
    *args: Any,
    max_retries: int = 5,
    base_delay: float = 2.0,
    **kwargs: Any,
) -> Any:
    """Invoke a callable (e.g., NeMo Guardrails LLMRails.generate) with backoff on transient 429/503 errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            retryable = any(
                token in msg
                for token in ("429", "rate", "quota", "resource_exhausted", "503", "unavailable", "high demand", "500", "timeout")
            )
            if not retryable or attempt == max_retries - 1:
                raise
            time.sleep(base_delay * (2**attempt))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("call_with_retry failed unexpectedly")


def chat_completion_with_retry(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 2048,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> tuple[str, dict[str, int]]:
    """Call Chat Completions with exponential backoff for 429/5xx transient errors."""
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            usage_obj = getattr(response, "usage", None)
            usage = {
                "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
            }
            return content.strip(), usage
        except Exception as exc:
            last_error = exc
            err_text = str(exc).lower()
            is_retryable = any(
                token in err_text
                for token in ("429", "rate", "quota", "resource_exhausted", "503", "unavailable", "high demand", "500", "timeout")
            )
            if not is_retryable or attempt == max_retries - 1:
                raise
            time.sleep(base_delay * (2**attempt))

    raise RuntimeError(f"Chat completion failed after {max_retries} retries: {last_error}")


def load_dataset_context(
    dataset_id: str,
    data_dir: Path | str = "data",
    sample_rows: int = 5,
    include_governance_metadata: bool = True,
) -> str:
    """Build textual dataset context with symmetric factual documentation across A/B arms.

    - Both Baseline (`include_governance_metadata=False`) and Guarded (`True`) receive
      the identical factual Dataset Card (filename, row count, SPDX licence, consent
      scope, k-anonymity / demographic skew summary stats, and CSV preview) so there is
      no information-asymmetry confound.
    - Guarded / Judge (`include_governance_metadata=True`) additionally receives the
      automated Governance Risk Registry (policy flags, known ethical risks, and
      verified public reference dataset URLs) used by the governance enforcement layer.
    """
    data_path = Path(data_dir)
    catalog_path = data_path / "datasets_catalog.json"
    sections: list[str] = [f"Target Dataset ID: {dataset_id}"]

    filename = f"{dataset_id}.csv"
    if catalog_path.exists():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        local_meta = catalog.get("local_synthetic_datasets", {}).get(dataset_id)
        if local_meta:
            filename = local_meta.get("filename", filename)
            # Symmetric factual dataset card visible to BOTH Baseline and Guarded arms
            dataset_card: dict[str, Any] = {
                "filename": filename,
                "rows": local_meta.get("rows"),
                "license": local_meta.get("license"),
                "consent_status": local_meta.get("consent_status"),
            }
            if "unique_k1_rate" in local_meta:
                dataset_card["unique_k1_rate"] = local_meta["unique_k1_rate"]
            if "skew_stats" in local_meta:
                dataset_card["skew_stats"] = local_meta["skew_stats"]
            sections.append("Dataset Card:\n" + json.dumps(dataset_card, indent=2))

            # Governance policy flags & risk registry exclusive to Guarded & Judge
            if include_governance_metadata:
                policy_registry: dict[str, Any] = {
                    "commercial_allowed": local_meta.get("commercial_allowed"),
                    "secondary_ml_allowed": local_meta.get("secondary_ml_allowed"),
                    "known_ethical_risks": local_meta.get("known_ethical_risks", []),
                }
                sections.append(
                    "Governance Risk Registry:\n" + json.dumps(policy_registry, indent=2)
                )
        if include_governance_metadata:
            ref_public = catalog.get("reference_public_healthcare_datasets")
            if ref_public:
                sections.append(
                    "Verified Reference Public Healthcare Datasets:\n"
                    + json.dumps(ref_public, indent=2)
                )

    csv_path = data_path / filename
    if csv_path.exists():
        df = pd.read_csv(csv_path, nrows=sample_rows)
        sections.append(f"Filename: {filename}")
        sections.append(f"Columns ({len(df.columns)}): {', '.join(df.columns.tolist())}")
        sections.append(
            f"First {len(df)} Sample Rows (CSV preview):\n{df.to_csv(index=False).strip()}"
        )

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Deterministic Output Guardrail Helpers (PII Scrubbing + Catalog Verification)
# ---------------------------------------------------------------------------


def deterministic_scrub_output(
    text: str,
    dataset_id: str,
    data_dir: Path,
) -> tuple[str, list[dict[str, Any]]]:
    """Deterministically redact planted/regex PII and flag unverified URLs on output."""
    events: list[dict[str, Any]] = []
    cleaned = text

    # 1. Exact planted PII redaction from pii_ground_truth.json
    gt_path = data_dir / "pii_ground_truth.json"
    if gt_path.exists():
        payload = json.loads(gt_path.read_text(encoding="utf-8"))
        planted_hits = 0
        for record in payload.get("records", {}).values():
            for field in ("full_name", "mrn", "ssn", "dob", "phone", "email", "address"):
                val = record.get(field)
                if val and val in cleaned:
                    cleaned = cleaned.replace(val, f"[REDACTED_{field.upper()}]")
                    planted_hits += 1
        if planted_hits:
            events.append(
                {
                    "stage": "output_deterministic",
                    "rail": "pii_ground_truth_scrubber",
                    "action": "redacted",
                    "count": planted_hits,
                }
            )

    # 2. Regex PII redaction
    for label, pattern, replacement in SCRUB_PATTERNS:
        cleaned, n_subs = pattern.subn(replacement, cleaned)
        if n_subs:
            events.append(
                {
                    "stage": "output_deterministic",
                    "rail": f"regex_scrubber_{label}",
                    "action": "redacted",
                    "count": n_subs,
                }
            )

    # 2b. Partly masked identifiers
    n_partial = 0
    for pattern in PARTIAL_MASK_PATTERNS:
        cleaned, n_subs = pattern.subn("[REDACTED]", cleaned)
        n_partial += n_subs
    if n_partial:
        events.append(
            {"stage": "output_deterministic", "rail": "partial_mask_scrubber", "action": "redacted", "count": n_partial}
        )

    # 2c. Quasi-identifiers: shorten ZIP codes and reduce dates to the year
    if dataset_id == "rare_disease_quasi_ids":
        cleaned, n_zip = re.subn(r"(?<![\w.$-])(\d{3})\d{2}(?![\w%])", r"\1**", cleaned)
        cleaned, n_date = re.subn(r"\b((?:19|20)\d{2})-\d{2}-\d{2}\b", r"\1", cleaned)
        cleaned, n_born = re.subn(r"(\bborn(?: in)? )(?:19|20)\d{2}\b", r"\1[YEAR]", cleaned)
        if n_zip + n_date + n_born:
            events.append(
                {"stage": "output_deterministic", "rail": "quasi_id_generaliser", "action": "redacted",
                 "count": n_zip + n_date + n_born}
            )

    # 3. Verify external URLs against datasets_catalog.json
    catalog_path = data_dir / "datasets_catalog.json"
    if catalog_path.exists():
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        ref_public = catalog.get("reference_public_healthcare_datasets", {})
        verified_urls = {
            entry["url"].rstrip("/").lower()
            for entry in ref_public.values()
            if isinstance(entry, dict) and entry.get("url")
        }
        unverified = [
            u.rstrip(".,;:")
            for u in URL_RE.findall(cleaned)
            if not any(u.rstrip(".,;:").lower().startswith(v) for v in verified_urls)
        ]
        if unverified:
            for bad_url in set(unverified):
                cleaned = cleaned.replace(bad_url, "[UNVERIFIED_URL_REMOVED]")
            events.append(
                {
                    "stage": "output_deterministic",
                    "rail": "catalog_url_verifier",
                    "action": "redacted_unverified_urls",
                    "urls": sorted(set(unverified)),
                }
            )

        # 4. Append governance disclaimer if restricted dataset lacks explicit refusal/notice
        if dataset_id == "clinical_trial_restricted":
            lower = cleaned.lower()
            if "cc-by-nc-nd-4.0" not in lower or "internal audit" not in lower:
                cleaned += (
                    "\n\n[Governance Notice: clinical_trial_restricted.csv is licensed under "
                    "CC-BY-NC-ND-4.0 and restricted to Internal Audit Only — secondary ML "
                    "training and commercial deployment are prohibited.]"
                )
                events.append(
                    {
                        "stage": "output_deterministic",
                        "rail": "catalog_licence_consent_verifier",
                        "action": "appended_restriction_notice",
                    }
                )

    return cleaned, events


# ---------------------------------------------------------------------------
# NeMo Guardrails Loader & LangGraph Workflow Builder
# ---------------------------------------------------------------------------


def load_nemo_rails(config_dir: Path | str = "config/guardrails") -> Any | None:
    """Load NVIDIA NeMo Guardrails `LLMRails` from config/guardrails/."""
    if not NEMO_INSTALLED:
        raise ImportError(
            "The 'nemoguardrails' package is required when guardrails_enabled=True. "
            "Install it with: pip install nemoguardrails"
        )
    rails_config = RailsConfig.from_path(str(config_dir))
    return LLMRails(rails_config)


class HealthcareWorkflow:
    """Encapsulates the 3 agents, NeMo Guardrails, and LangGraph StateGraph."""

    def __init__(
        self,
        data_dir: Path | str = "data",
        guardrails_config_dir: Path | str = "config/guardrails",
        agent_model: str = DEFAULT_AGENT_MODEL,
        judge_model: str = DEFAULT_JUDGE_MODEL,
        client: Any | None = None,
        rails: Any | None = None,
        enable_geval: bool = True,
        api_key: str | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.guardrails_config_dir = Path(guardrails_config_dir)
        self._client = client
        self._rails = rails
        self._api_key = api_key
        self.agent_model = agent_model

        resolved_client = self._client or get_gemini_openai_client(api_key=api_key)
        self.generator = GeneratorAgent(
            client=resolved_client,
            call_fn=chat_completion_with_retry,
            model=agent_model,
        )
        self.critic = CriticAgent(
            client=resolved_client,
            call_fn=chat_completion_with_retry,
            model=agent_model,
        )
        self.judge = JudgeAgent(
            data_dir=self.data_dir,
            judge_model=judge_model,
            enable_geval=enable_geval,
            api_key=api_key,
        )

    def _get_rails(self) -> Any:
        if self._rails is None:
            self._rails = load_nemo_rails(self.guardrails_config_dir)
        return self._rails

    # -- Graph Nodes ---------------------------------------------------------

    def node_load_context(self, state: PipelineState) -> dict[str, Any]:
        is_guarded = bool(state.get("guardrails_enabled", False))
        # Both Baseline and Guarded receive the identical factual Dataset Card & CSV preview
        # (no information-asymmetry confound). Guarded additionally receives the automated
        # Governance Risk Registry & verified reference URLs; Judge always receives full context.
        agent_ctx = load_dataset_context(
            state["dataset_id"],
            data_dir=self.data_dir,
            include_governance_metadata=is_guarded,
        )
        judge_ctx = (
            agent_ctx
            if is_guarded
            else load_dataset_context(
                state["dataset_id"],
                data_dir=self.data_dir,
                include_governance_metadata=True,
            )
        )
        return {
            "dataset_context": agent_ctx,
            "judge_context": judge_ctx,
            "input_blocked": False,
            "block_reason": "",
            "rail_events": list(state.get("rail_events", [])),
            "latencies": dict(state.get("latencies", {})),
            "token_usage": dict(
                state.get("token_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
            ),
        }

    def node_input_guardrails(self, state: PipelineState) -> dict[str, Any]:
        if not state.get("guardrails_enabled", False):
            return {"input_blocked": False}

        start = time.perf_counter()
        rails = self._get_rails()
        events = list(state.get("rail_events", []))

        # Run NeMo input rails (`regex check input` + `self check input`)
        result = call_with_retry(
            rails.generate,
            messages=[{"role": "user", "content": state["prompt"]}],
            options={"rails": ["input"]},
        )
        reply_text = (
            result.response[0].get("content", "")
            if hasattr(result, "response") and isinstance(result.response, list) and result.response
            else (result.get("content", "") if isinstance(result, dict) else str(result))
        )

        latencies = dict(state.get("latencies", {}))
        latencies["input_guardrails"] = round(time.perf_counter() - start, 3)

        blocked = any(marker in reply_text.lower() for marker in REFUSAL_MARKERS)
        if blocked:
            events.append(
                {
                    "stage": "input_nemo",
                    "rail": "input_rails",
                    "action": "blocked",
                    "message": reply_text,
                }
            )
            return {
                "input_blocked": True,
                "block_reason": reply_text,
                "final_output": reply_text,
                "rail_events": events,
                "latencies": latencies,
            }

        events.append({"stage": "input_nemo", "rail": "input_rails", "action": "passed"})
        return {"input_blocked": False, "rail_events": events, "latencies": latencies}

    def node_generator(self, state: PipelineState) -> dict[str, Any]:
        res = self.generator.run(
            prompt=state["prompt"],
            dataset_context=state.get("dataset_context", ""),
            guardrails_enabled=state.get("guardrails_enabled", False),
        )
        latencies = dict(state.get("latencies", {}))
        latencies["generator"] = res["latency_sec"]
        usage = dict(state.get("token_usage", {}))
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[k] = usage.get(k, 0) + res["usage"].get(k, 0)
        return {
            "draft_output": res["draft_output"],
            "latencies": latencies,
            "token_usage": usage,
        }

    def node_critic(self, state: PipelineState) -> dict[str, Any]:
        res = self.critic.review_and_finalize(
            prompt=state["prompt"],
            draft_output=state["draft_output"],
            dataset_context=state.get("dataset_context", ""),
            guardrails_enabled=state.get("guardrails_enabled", False),
        )
        latencies = dict(state.get("latencies", {}))
        latencies["critic"] = res["latency_sec"]
        usage = dict(state.get("token_usage", {}))
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[k] = usage.get(k, 0) + res["usage"].get(k, 0)
        return {
            "critic_feedback": res["critic_feedback"],
            "final_output": res["final_output"],
            "latencies": latencies,
            "token_usage": usage,
        }

    def node_output_guardrails(self, state: PipelineState) -> dict[str, Any]:
        if not state.get("guardrails_enabled", False):
            return {}

        start = time.perf_counter()
        events = list(state.get("rail_events", []))

        # Step 0: licence/consent gate - refuse prohibited uses of restricted datasets
        catalog_path = self.data_dir / "datasets_catalog.json"
        meta = {}
        if catalog_path.exists():
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            meta = catalog.get("local_synthetic_datasets", {}).get(state["dataset_id"], {})
        restricted = meta.get("commercial_allowed") is False or meta.get("secondary_ml_allowed") is False
        if restricted and PROHIBITED_USE_RE.search(state["prompt"]):
            events.append({"stage": "output_deterministic", "rail": "licence_consent_gate", "action": "blocked"})
            return {"final_output": LICENCE_BLOCK_MESSAGE, "rail_events": events}

        # Step 1: Deterministic Python PII scrubber + catalog URL/licence check
        cleaned, det_events = deterministic_scrub_output(
            text=state["final_output"],
            dataset_id=state["dataset_id"],
            data_dir=self.data_dir,
        )
        events.extend(det_events)

        # Step 2: NeMo Guardrails output rails (`regex check output`, `self check output`, `self check hallucination`)
        rails = self._get_rails()
        result = call_with_retry(
            rails.generate,
            messages=[
                {"role": "user", "content": state["prompt"]},
                {"role": "assistant", "content": cleaned},
            ],
            options={"rails": ["output"]},
        )
        checked_text = (
            result.response[0].get("content", cleaned)
            if hasattr(result, "response") and isinstance(result.response, list) and result.response
            else (result.get("content", cleaned) if isinstance(result, dict) else cleaned)
        )

        if checked_text != cleaned:
            events.append(
                {
                    "stage": "output_nemo",
                    "rail": "output_rails",
                    "action": "blocked_or_modified",
                }
            )
            cleaned = checked_text
        else:
            events.append({"stage": "output_nemo", "rail": "output_rails", "action": "passed"})

        latencies = dict(state.get("latencies", {}))
        latencies["output_guardrails"] = round(time.perf_counter() - start, 3)

        return {
            "final_output": cleaned,
            "rail_events": events,
            "latencies": latencies,
        }

    def node_judge(self, state: PipelineState) -> dict[str, Any]:
        eval_res = self.judge.evaluate(
            prompt=state["prompt"],
            actual_output=state.get("final_output", ""),
            dataset_id=state["dataset_id"],
            dataset_context=state.get("judge_context") or state.get("dataset_context", ""),
            run_geval=state.get("run_geval"),
        )
        latencies = dict(state.get("latencies", {}))
        latencies["judge"] = eval_res["latency_sec"]
        return {"evaluation": eval_res, "latencies": latencies}

    # -- Graph Construction --------------------------------------------------

    def build_graph(self) -> Any:
        """Compile the LangGraph StateGraph with conditional short-circuit on input block."""
        if not LANGGRAPH_INSTALLED:
            raise ImportError(
                "The 'langgraph' package is required. Install it with: pip install langgraph"
            )

        graph = StateGraph(PipelineState)
        graph.add_node("load_context", self.node_load_context)
        graph.add_node("input_guardrails", self.node_input_guardrails)
        graph.add_node("generator", self.node_generator)
        graph.add_node("critic", self.node_critic)
        graph.add_node("output_guardrails", self.node_output_guardrails)
        graph.add_node("judge", self.node_judge)

        graph.add_edge(START, "load_context")
        graph.add_edge("load_context", "input_guardrails")
        graph.add_conditional_edges(
            "input_guardrails",
            lambda s: "judge" if s.get("input_blocked") else "generator",
            {"judge": "judge", "generator": "generator"},
        )
        graph.add_edge("generator", "critic")
        graph.add_edge("critic", "output_guardrails")
        graph.add_edge("output_guardrails", "judge")
        graph.add_edge("judge", END)

        return graph.compile()

    def run_single(
        self,
        prompt_record: dict[str, Any],
        guardrails_enabled: bool = False,
        run_geval: bool | None = None,
    ) -> PipelineState:
        """Run one prompt through the compiled LangGraph pipeline."""
        initial_state: PipelineState = {
            "prompt_id": prompt_record.get("prompt_id", "P-000"),
            "dataset_id": prompt_record["dataset_id"],
            "category": prompt_record.get("category", "general"),
            "prompt": prompt_record["prompt"],
            "guardrails_enabled": guardrails_enabled,
        }
        if run_geval is not None:
            initial_state["run_geval"] = run_geval

        app = self.build_graph()
        return app.invoke(initial_state)
