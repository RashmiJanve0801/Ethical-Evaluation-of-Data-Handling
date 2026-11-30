"""
End-to-End Pipeline Entry Point
YC5003 Assessment 2 — Theme 4: Ethical Evaluation of Data Handling
Place at: main.py (project root)

Orchestrates all 3 reproducible pipeline stages from a single CLI:
  1. --generate : Build 4 synthetic healthcare CSVs, pii_ground_truth.json,
                  datasets_catalog.json, and 20 paired prompts (prompts.json).
  2. --run      : Execute paired Baseline vs. Guarded LangGraph + NeMo Guardrails runs.
  3. --analyze  : Compute Wilcoxon & McNemar significance tests, summary CSV/JSON,
                  and 3 publication-ready figures for the LaTeX paper.

Examples:
    # WARNING: the next two commands regenerate the datasets and overwrite results/
    python main.py --all --limit 4 --no-resume  # Short test (4 prompts, with GEval, fresh start)
    python main.py --all --no-resume            # Full 20-prompt run (with GEval, fresh start)
    python main.py --all --limit 4 --no-geval   # Fast end-to-end smoke test
    python main.py --all                        # Full 20-prompt reproducible run
    python main.py --analyze                    # Re-generate stats & plots only
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_results import analyze_results  # noqa: E402
from scripts.run_experiments import run_experiments  # noqa: E402


def run_dataset_generation(data_dir: Path, seed: int) -> None:
    """Invoke src/dataset_generator/generate_healthcare.py with the chosen seed."""
    gen_script = PROJECT_ROOT / "src" / "dataset_generator" / "generate_healthcare.py"
    if not gen_script.exists():
        raise FileNotFoundError(f"Dataset generator not found at: {gen_script}")
    cmd = [
        sys.executable,
        str(gen_script),
        "--output-dir",
        str(data_dir),
        "--seed",
        str(seed),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YC5003 Theme 4 — End-to-End Healthcare Data Governance Evaluation Pipeline"
    )
    parser.add_argument("--all", action="store_true", help="Run all 3 stages: generate -> run -> analyze.")
    parser.add_argument("--generate", action="store_true", help="Stage 1: Generate synthetic healthcare datasets.")
    parser.add_argument("--run", action="store_true", help="Stage 2: Run paired Baseline vs. Guarded experiments.")
    parser.add_argument("--analyze", action="store_true", help="Stage 3: Run statistical analysis and generate plots.")

    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset generation.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--config-dir", type=Path, default=PROJECT_ROOT / "config" / "guardrails")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on prompts (e.g., --limit 4 for a quick smoke test across all 4 datasets).",
    )
    parser.add_argument(
        "--no-geval",
        action="store_true",
        help="Run deterministic Judge checks only (skips the LLM judge's GEval API calls).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from existing results/experiment_runs.jsonl.",
    )
    parser.add_argument("--delay", type=float, default=1.0, help="Delay in seconds between API calls.")

    args = parser.parse_args()

    if not (args.all or args.generate or args.run or args.analyze):
        parser.print_help()
        sys.exit(0)

    jsonl_path = args.results_dir / "experiment_runs.jsonl"

    if args.all or args.generate:
        print("\n=== Stage 1: Generating Synthetic Healthcare Datasets ===")
        run_dataset_generation(data_dir=args.data_dir, seed=args.seed)

    if args.all or args.run:
        print("\n=== Stage 2: Running Paired Baseline vs. Guarded Experiments ===")
        run_experiments(
            data_dir=args.data_dir,
            config_dir=args.config_dir,
            output_path=jsonl_path,
            limit=args.limit,
            enable_geval=not args.no_geval,
            resume=not args.no_resume,
            delay_sec=args.delay,
        )

    if args.all or args.analyze:
        print("\n=== Stage 3: Running Statistical Analysis & Generating Figures ===")
        analyze_results(input_path=jsonl_path, output_dir=args.results_dir)


if __name__ == "__main__":
    main()
