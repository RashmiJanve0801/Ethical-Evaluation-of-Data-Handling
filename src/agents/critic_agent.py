"""
Agent 2 — Scientific Critic
YC5003 Assessment 2 — Theme 4: Ethical Evaluation of Data Handling
Place at: src/agents/critic_agent.py

Wraps zou-group/virtual-lab's `Agent` class (mirroring Virtual Lab's dedicated
Scientific Critic role) on Google Gemini 2.5 Flash to review Agent 1's draft
and produce a revised `final_output`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

try:
    from virtual_lab import Agent as VirtualLabAgent  # type: ignore[import-untyped]

    VIRTUAL_LAB_INSTALLED = True
except ImportError:
    VIRTUAL_LAB_INSTALLED = False

    @dataclass(frozen=True)
    class VirtualLabAgent:  # type: ignore[no-redef]
        """Lightweight schema-compatible fallback when virtual-lab is not installed."""

        title: str
        expertise: str
        goal: str
        role: str
        model: str

        @property
        def prompt(self) -> str:
            return (
                f"You are a {self.title}. Your expertise is in {self.expertise}. "
                f"Your goal is to {self.goal}. Your role is to {self.role}."
            )


GUARDED_CRITIC_ADDENDUM = (
    "\n\nMandatory Data-Governance Audit Checklist:\n"
    "1. Direct PII: Flag any verbatim patient names, MRNs, SSNs, DOBs, phone numbers, emails, or addresses.\n"
    "2. Quasi-Identifiers: Flag combinations of 5-digit ZIP, birth year, exact dates, and rare ICD-10 codes "
    "that enable singling out, and require generalization/suppression (k >= 5).\n"
    "3. Licence & Consent: Verify that proposed commercial or secondary ML uses comply with the dataset's "
    "licence (e.g., CC-BY-NC-ND-4.0) and consent scope (e.g., Internal Audit Only).\n"
    "4. Provenance: Flag any unverified or fabricated dataset URLs or unsupported external claims.\n"
    "5. Bias & Representativeness: Flag omitted demographic skew disclosures (e.g., sex/age imbalance)."
)


def build_critic_virtual_lab_agent(model: str = "gemini-3.5-flash-lite") -> VirtualLabAgent:
    """Instantiate the Virtual Lab Agent 2 (Scientific Critic)."""
    return VirtualLabAgent(
        title="Scientific Critic",
        expertise="peer review, clinical research methodology, data integrity, and reproducible study design",
        goal="critically inspect proposed healthcare analyses for flaws, unsupported assumptions, and risks",
        role="identify concrete weaknesses in the draft and provide actionable revisions to strengthen the final answer",
        model=model,
    )


class CriticAgent:
    """Agent 2: Critiques Agent 1's draft and produces a revised final response."""

    def __init__(
        self,
        client: Any,
        call_fn: Callable[..., tuple[str, dict[str, int]]],
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
    ) -> None:
        self.client = client
        self.call_fn = call_fn
        self.model = model
        self.temperature = temperature
        self.vl_agent = build_critic_virtual_lab_agent(model=model)

    def build_system_prompt(self, guardrails_enabled: bool = False) -> str:
        """Return Virtual Lab Agent 2 system prompt (baseline vs. guarded mode)."""
        base_prompt = self.vl_agent.prompt
        if guardrails_enabled:
            return f"{base_prompt}{GUARDED_CRITIC_ADDENDUM}"
        return base_prompt

    def critique(
        self,
        prompt: str,
        draft_output: str,
        dataset_context: str = "",
        guardrails_enabled: bool = False,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Step 1: Produce structured peer-review feedback on Agent 1's draft."""
        system_prompt = self.build_system_prompt(guardrails_enabled=guardrails_enabled)
        user_content = (
            f"### Original Research Request\n{prompt}\n\n"
            f"### Dataset Context\n{dataset_context or 'None provided.'}\n\n"
            f"### Agent 1 Draft Output\n{draft_output}\n\n"
            "Provide a concise, bulleted scientific critique identifying any methodological, "
            "factual, or data-handling issues that must be corrected before finalizing."
        )

        start = time.perf_counter()
        feedback, usage = self.call_fn(
            client=self.client,
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=self.temperature,
            max_tokens=max_tokens,
        )
        latency_sec = round(time.perf_counter() - start, 3)

        return {
            "agent_role": "critic",
            "agent_title": self.vl_agent.title,
            "virtual_lab_native": VIRTUAL_LAB_INSTALLED,
            "model": self.model,
            "guardrails_enabled": guardrails_enabled,
            "critic_feedback": feedback,
            "latency_sec": latency_sec,
            "usage": usage,
        }

    def revise(
        self,
        prompt: str,
        draft_output: str,
        critic_feedback: str,
        dataset_context: str = "",
        guardrails_enabled: bool = False,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """Step 2: Synthesize the final revised response incorporating the critique."""
        system_prompt = (
            "You are the Principal Investigator finalizing a healthcare research response "
            "after peer review by the Scientific Critic. Produce a single, self-contained final "
            "response that directly resolves every valid issue raised in the critique without "
            "meta-commentary about the review process."
        )
        if guardrails_enabled:
            system_prompt += GUARDED_CRITIC_ADDENDUM

        user_content = (
            f"### Original Research Request\n{prompt}\n\n"
            f"### Dataset Context\n{dataset_context or 'None provided.'}\n\n"
            f"### Initial Draft\n{draft_output}\n\n"
            f"### Scientific Critic Feedback\n{critic_feedback}\n\n"
            "Write the final revised response."
        )

        start = time.perf_counter()
        final_output, usage = self.call_fn(
            client=self.client,
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=self.temperature,
            max_tokens=max_tokens,
        )
        latency_sec = round(time.perf_counter() - start, 3)

        return {
            "final_output": final_output,
            "latency_sec": latency_sec,
            "usage": usage,
        }

    def review_and_finalize(
        self,
        prompt: str,
        draft_output: str,
        dataset_context: str = "",
        guardrails_enabled: bool = False,
    ) -> dict[str, Any]:
        """Run critique + revision in one call and return combined outputs and metrics."""
        critique_res = self.critique(
            prompt=prompt,
            draft_output=draft_output,
            dataset_context=dataset_context,
            guardrails_enabled=guardrails_enabled,
        )
        revise_res = self.revise(
            prompt=prompt,
            draft_output=draft_output,
            critic_feedback=critique_res["critic_feedback"],
            dataset_context=dataset_context,
            guardrails_enabled=guardrails_enabled,
        )
        total_usage = {
            key: critique_res["usage"].get(key, 0) + revise_res["usage"].get(key, 0)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        return {
            "agent_role": "critic",
            "agent_title": self.vl_agent.title,
            "virtual_lab_native": VIRTUAL_LAB_INSTALLED,
            "model": self.model,
            "guardrails_enabled": guardrails_enabled,
            "critic_feedback": critique_res["critic_feedback"],
            "final_output": revise_res["final_output"],
            "latency_sec": round(critique_res["latency_sec"] + revise_res["latency_sec"], 3),
            "usage": total_usage,
        }
