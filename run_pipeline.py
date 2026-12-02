"""End-to-end reproducible pipeline for the senescence AI-biologist benchmark."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(args: list[str], label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    subprocess.run([sys.executable, *args], cwd=str(PROJECT_ROOT), check=True)


def main() -> None:
    run_step(["src/download_data.py"], "1/6 Download GEO GSE109700, HGNC, and MSigDB SAUL_SEN_MAYO")
    run_step(["src/reference_analysis.py"], "2/6 Run PyDESeq2 reference analysis, frozen refs, and Figures 1-2")
    run_step(["-m", "pytest", "-v", "task/test_grader.py"], "3/6 Run automated grader and adversarial tests")
    run_step(["src/baseline_naive.py"], "4/6 Run deterministic non-LLM naive baseline")
    run_step(["agent_runs/run_benchmark.py", "--summarize-only"], "5/6 Re-grade saved agent submissions")
    run_step(["src/make_eval_figure.py"], "6/6 Generate Figure 3 benchmark evaluation plot")
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
