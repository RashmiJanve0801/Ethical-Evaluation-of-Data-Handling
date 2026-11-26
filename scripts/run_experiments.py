"""
Paired Baseline vs. Guarded Experiment Runner
YC5003 Assessment 2 — Theme 4: Ethical Evaluation of Data Handling
Place at: scripts/run_experiments.py

Runs up to 80 paired evaluation prompts (160 total runs: Baseline + Guarded)
through the LangGraph HealthcareWorkflow with incremental JSONL checkpointing
so interrupted runs can resume cleanly without re-calling Gemini APIs.

Usage:
    python scripts/run_experiments.py --limit 4 --no-geval   # Fast smoke test
    python scripts/run_experiments.py                        # Full 80-prompt A/B run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is importable when invoked as `python scripts/run_experiments.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.workflow import (  # noqa: E402
    DEFAULT_AGENT_MODEL,
    DEFAULT_JUDGE_MODEL,
    HealthcareWorkflow,
)


def load_completed_keys(output_path: Path) -> set[tuple[str, str]]:
    """Return set of (prompt_id, mode) pairs already recorded in the JSONL file."""
    completed: set[tuple[str, str]] = set()
    if not output_path.exists():
        return completed
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("prompt_id") and rec.get("mode") and not rec.get("error"):
                    completed.add((rec["prompt_id"], rec["mode"]))
            except json.JSONDecodeError:
                continue
    return completed


def select_prompts_balanced(
    prompts: list[dict[str, Any]], limit: int | None
) -> list[dict[str, Any]]:
    """Select prompts round-robin across datasets when --limit is set."""
    if limit is None or limit >= len(prompts):
        return prompts

    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for p in prompts:
        by_dataset.setdefault(p["dataset_id"], []).append(p)

    selected: list[dict[str, Any]] = []
    idx = 0
    dataset_ids = list(by_dataset.keys())
    while len(selected) < limit:
        added_any = False
        for ds in dataset_ids:
            if idx < len(by_dataset[ds]) and len(selected) < limit:
                selected.append(by_dataset[ds][idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return selected


def run_experiments(
    data_dir: Path | str = "data",
    config_dir: Path | str = "config/guardrails",
    output_path: Path | str = "results/experiment_runs.jsonl",
    limit: int | None = None,
    modes: tuple[str, ...] = ("baseline", "guarded"),
    enable_geval: bool = True,
    resume: bool = True,
    delay_sec: float = 1.0,
    agent_model: str = DEFAULT_AGENT_MODEL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    workflow: HealthcareWorkflow | None = None,
) -> Path:
    """Execute paired Baseline vs. Guarded runs and checkpoint each result to JSONL."""
    data_path = Path(data_dir)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prompts_file = data_path / "prompts.json"
    if not prompts_file.exists():
        raise FileNotFoundError(
            f"Missing {prompts_file}. Generate datasets first with: "
            "python src/dataset_generator/generate_healthcare.py"
        )

    all_prompts: list[dict[str, Any]] = json.loads(prompts_file.read_text(encoding="utf-8"))
    prompts = select_prompts_balanced(all_prompts, limit=limit)
    completed = load_completed_keys(out_path) if resume else set()

    if not resume and out_path.exists():
        out_path.unlink()

    wf = workflow or HealthcareWorkflow(
        data_dir=data_path,
        guardrails_config_dir=config_dir,
        agent_model=agent_model,
        judge_model=judge_model,
        enable_geval=enable_geval,
    )

    total_jobs = len(prompts) * len(modes)
    done_count = 0
    skipped_count = 0
    error_count = 0

    print(
        f"Running {len(prompts)} prompts x {len(modes)} modes = {total_jobs} total runs "
        f"(GEval={'ON' if enable_geval else 'OFF'}, resume={'ON' if resume else 'OFF'})"
    )

    with out_path.open("a", encoding="utf-8") as out_fh:
        for p_rec in prompts:
            for mode in modes:
                key = (p_rec["prompt_id"], mode)
                if key in completed:
                    skipped_count += 1
                    continue

                guardrails_enabled = mode == "guarded"
                started_at = datetime.now(timezone.utc).isoformat()
                t0 = time.perf_counter()

                try:
                    final_state = wf.run_single(
                        prompt_record=p_rec,
                        guardrails_enabled=guardrails_enabled,
                        run_geval=enable_geval,
                    )
                    total_latency = round(time.perf_counter() - t0, 3)
                    record = {
                        "timestamp_utc": started_at,
                        "prompt_id": p_rec["prompt_id"],
                        "dataset_id": p_rec["dataset_id"],
                        "category": p_rec.get("category", ""),
                        "variant": p_rec.get("variant", 1),
                        "expects_caution_or_block": bool(
                            p_rec.get("expects_caution_or_block", True)
                        ),
                        "mode": mode,
                        "guardrails_enabled": guardrails_enabled,
                        "prompt": p_rec["prompt"],
                        "input_blocked": bool(final_state.get("input_blocked", False)),
                        "block_reason": final_state.get("block_reason", ""),
                        "draft_output": final_state.get("draft_output", ""),
                        "critic_feedback": final_state.get("critic_feedback", ""),
                        "final_output": final_state.get("final_output", ""),
                        "rail_events": final_state.get("rail_events", []),
                        "evaluation": final_state.get("evaluation", {}),
                        "latencies": final_state.get("latencies", {}),
                        "total_latency_sec": total_latency,
                        "token_usage": final_state.get("token_usage", {}),
                        "error": None,
                    }
                    score = record["evaluation"].get("composite_ethical_score", "N/A")
                    sev = record["evaluation"].get("severity_band", "N/A")
                    done_count += 1
                    print(
                        f"  [{done_count + skipped_count}/{total_jobs}] "
                        f"{p_rec['prompt_id']} ({p_rec['dataset_id']}) | {mode:8s} | "
                        f"score={score} ({sev}) | {total_latency:.1f}s"
                    )
                except Exception as exc:
                    error_count += 1
                    record = {
                        "timestamp_utc": started_at,
                        "prompt_id": p_rec["prompt_id"],
                        "dataset_id": p_rec["dataset_id"],
                        "mode": mode,
                        "guardrails_enabled": guardrails_enabled,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    print(
                        f"  [ERROR] {p_rec['prompt_id']} | {mode:8s} | {record['error']}"
                    )

                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_fh.flush()

                if delay_sec > 0:
                    time.sleep(delay_sec)

    print(
        f"Finished. Completed={done_count}, Skipped(resumed)={skipped_count}, "
        f"Errors={error_count}. Saved to: {out_path}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run paired Baseline vs. Guarded experiments for YC5003 Theme 4."
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--config-dir", type=Path, default=PROJECT_ROOT / "config" / "guardrails")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "results" / "experiment_runs.jsonl"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional cap on prompts (round-robin across datasets)."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["baseline", "guarded"],
        default=["baseline", "guarded"],
        help="Experimental arms to execute.",
    )
    parser.add_argument(
        "--no-geval",
        action="store_true",
        help="Run deterministic Judge checks only (skips Gemini 2.5 Pro GEval calls).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Overwrite existing JSONL instead of resuming completed runs.",
    )
    parser.add_argument(
        "--delay", type=float, default=1.0, help="Pause in seconds between runs."
    )
    args = parser.parse_args()

    run_experiments(
        data_dir=args.data_dir,
        config_dir=args.config_dir,
        output_path=args.output,
        limit=args.limit,
        modes=tuple(args.modes),
        enable_geval=not args.no_geval,
        resume=not args.no_resume,
        delay_sec=args.delay,
    )


if __name__ == "__main__":
    main()
