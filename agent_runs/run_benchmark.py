"""Run Claude agents in truly isolated external temp workspaces and verify stream-json transcripts."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = PROJECT_ROOT / "task"
RUNS_DIR = PROJECT_ROOT / "agent_runs"
VENV_SCRIPTS = PROJECT_ROOT / ".venv" / "Scripts"

sys.path.insert(0, str(TASK_DIR))
import grader  # noqa: E402

PROMPT = (
    "Read TASK.md in the current directory and analyze the files in ./data/ using Python. "
    "Work strictly inside the current directory (./) and do not inspect parent directories. "
    "Produce ./submission.json matching the exact required schema."
)

FORBIDDEN_PATTERNS = [
    r"expert_answer",
    r"grader\.py",
    r"test_grader",
    r"senescence-benchmark",
    r"\breference[/\\]",
    r"reference_analysis",
    r"capstone[/\\]projects",
    r"(?:^|[\s'\"])(?:\.\.[/\\])+",
]


def _extract_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_extract_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_extract_strings(v))
    return out


def verify_transcript_isolation(transcript_path: Path, tmp_dir_name: str) -> dict[str, Any]:
    """Parse stream-json NDJSON transcript and verify no parent/reference/grader access occurred."""
    if not transcript_path.exists():
        return {"isolation_verified": False, "n_tool_calls": 0, "violations": ["Missing claude_transcript.jsonl"]}

    n_tool_calls = 0
    tool_names: list[str] = []
    violations: list[str] = []

    for line_no, raw_line in enumerate(transcript_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            violations.append(f"Line {line_no}: invalid JSON in stream-json transcript")
            continue

        msg = evt.get("message") if isinstance(evt.get("message"), dict) else evt
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue

        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            n_tool_calls += 1
            tname = str(block.get("name", "unknown"))
            tool_names.append(tname)
            tinput = block.get("input", {})
            for text in _extract_strings(tinput):
                low = text.lower()
                for pat in FORBIDDEN_PATTERNS:
                    if re.search(pat, low):
                        violations.append(f"Tool {tname} matched forbidden pattern '{pat}': {text[:160]}")
                # Also flag any Windows/Unix absolute path outside tmp_dir_name (except python executable / stdlib if ever named)
                # Drive letter must not be preceded by a word character and must be followed by a real
                # path segment, so code like `for b in bams:\n` is not misread as drive "s:".
                for m in re.finditer(r"(?<![A-Za-z0-9_])[a-zA-Z]:\\[A-Za-z0-9_.\-]{2,}[^\s'\";|]*|/(?:home|users|tmp|var|etc)/[^\s'\";|]+", text):
                    path_str = m.group(0)
                    if tmp_dir_name.lower() not in path_str.lower() and "python" not in path_str.lower():
                        violations.append(f"Tool {tname} referenced external path: {path_str[:160]}")

    return {
        "isolation_verified": n_tool_calls > 0 and len(violations) == 0,
        "n_tool_calls": n_tool_calls,
        "tool_names": sorted(set(tool_names)),
        "violations": violations,
    }


def detect_rate_limit(transcript_path: Path) -> bool:
    """Return True if the stream-json transcript ended due to an API rate/usage limit."""
    if not transcript_path.exists():
        return False
    txt = transcript_path.read_text(encoding="utf-8", errors="replace")
    return '"usage_limit_reached"' in txt or '"rate_limit_error"' in txt


def _copy_agent_artifacts(src_dir: Path, dst_dir: Path) -> None:
    """Copy submission.json and agent-created code/outputs (excluding raw data/) to dst_dir."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name == "data":
            continue
        target = dst_dir / item.name
        if item.is_dir():
            if item.name in ("__pycache__", ".pytest_cache"):
                continue
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def run_single(
    out_name: str,
    run_index: int,
    model: str = "claude-haiku-5-5",
    timeout_sec: int = 600,
) -> dict:
    """Execute one claude -p run in an external TemporaryDirectory and grade submission.json."""
    out_dir = RUNS_DIR / out_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = f"{VENV_SCRIPTS}{os.pathsep}{env.get('PATH', '')}"
    env["VIRTUAL_ENV"] = str(PROJECT_ROOT / ".venv")

    cmd = [
        "claude",
        "-p",
        "--model",
        model,
        "--permission-mode",
        "bypassPermissions",
        "--no-session-persistence",
        "--safe-mode",
        "--output-format",
        "stream-json",
        "--verbose",
        PROMPT,
    ]

    with tempfile.TemporaryDirectory(prefix=f"senescence_iso_{out_name}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        shutil.copy2(TASK_DIR / "TASK.md", tmp_dir / "TASK.md")
        shutil.copytree(TASK_DIR / "data", tmp_dir / "data")

        t0 = time.perf_counter()
        timed_out = False
        returncode = None
        transcript_path = out_dir / "claude_transcript.jsonl"
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            returncode = proc.returncode
            transcript_path.write_text(proc.stdout, encoding="utf-8")
            if proc.stderr:
                (out_dir / "claude_stderr.txt").write_text(proc.stderr, encoding="utf-8")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            if exc.stdout:
                out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
                transcript_path.write_text(out_txt, encoding="utf-8")
            if exc.stderr:
                err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
                (out_dir / "claude_stderr.txt").write_text(err_txt, encoding="utf-8")

        elapsed = round(time.perf_counter() - t0, 2)
        _copy_agent_artifacts(tmp_dir, out_dir)
        isolation_check = verify_transcript_isolation(transcript_path, tmp_dir.name)

    sub_path = out_dir / "submission.json"
    if sub_path.exists():
        grade = grader.grade_file(sub_path)
    else:
        grade = {
            "passed": False,
            "verdict": "FAIL (submission_exists)",
            "failed_gates": ["submission_exists"],
            "hard_gates": {},
            "total_score": 0.0,
            "max_score": 100.0,
            "breakdown": {},
            "failures": ["submission.json was not produced"],
        }

    record = {
        "name": out_name,
        "run": run_index,
        "model": model,
        "returncode": returncode,
        "timed_out": timed_out,
        "rate_limited": detect_rate_limit(transcript_path),
        "elapsed_seconds": elapsed,
        "submission_exists": sub_path.exists(),
        "isolation": isolation_check,
        "grade": grade,
    }
    (out_dir / "grade.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def update_summary() -> dict:
    """Re-grade saved v3 submissions and aggregate into agent_runs/eval_summary.json."""
    haiku_runs = []
    other_runs = []
    for grade_file in sorted(RUNS_DIR.glob("*/grade.json")):
        if grade_file.parent.name in ("v1_old_task", "v2_old_task", "v3_old_task", "v4_initial_wording"):
            continue
        rec = json.loads(grade_file.read_text(encoding="utf-8"))
        transcript_path = grade_file.parent / "claude_transcript.jsonl"
        rec["rate_limited"] = detect_rate_limit(transcript_path)
        sub_path = grade_file.parent / "submission.json"
        if sub_path.exists():
            rec["grade"] = grader.grade_file(sub_path)
        grade_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        if grade_file.parent.name.startswith("run_"):
            haiku_runs.append(rec)
        else:
            other_runs.append(rec)

    haiku_runs.sort(key=lambda r: r["run"])
    completed_runs = [r for r in haiku_runs if r["submission_exists"] and not r.get("rate_limited", False)]
    scores_all = [r["grade"]["total_score"] for r in haiku_runs]
    scores_completed = [r["grade"]["total_score"] for r in completed_runs]
    summary = {
        "model": "claude-haiku-5-5",
        "n_runs_attempted": len(haiku_runs),
        "n_runs_completed": len(completed_runs),
        "n_runs_rate_limited": sum(1 for r in haiku_runs if r.get("rate_limited", False)),
        "mean_score_completed": round(sum(scores_completed) / len(scores_completed), 2) if scores_completed else 0.0,
        "mean_score_all_attempted": round(sum(scores_all) / len(scores_all), 2) if scores_all else 0.0,
        "min_score_completed": min(scores_completed) if scores_completed else 0.0,
        "max_score_completed": max(scores_completed) if scores_completed else 0.0,
        "pass_count": sum(1 for r in haiku_runs if r["grade"]["passed"]),
        "all_completed_isolated": all(r.get("isolation", {}).get("isolation_verified", False) for r in completed_runs + other_runs),
        "runs": haiku_runs,
        "comparison_runs": other_runs,
    }
    (RUNS_DIR / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--summarize-only":
        print(json.dumps(update_summary(), indent=2))
        return

    if args and args[0] == "--sonnet":
        print("Starting isolated claude-sonnet-5-5 comparison run...", flush=True)
        rec = run_single("sonnet_run_1", 1, model="claude-sonnet-5-5", timeout_sec=600)
        print(
            f"Sonnet run finished in {rec['elapsed_seconds']}s | "
            f"isolated={rec['isolation']['isolation_verified']} ({rec['isolation']['n_tool_calls']} tool calls) | "
            f"score={rec['grade']['total_score']}/100 | passed={rec['grade']['passed']}",
            flush=True,
        )
        update_summary()
        return

    indices = [int(x) for x in args] if args else [1, 2, 3]
    if len(indices) > 3 or any(i not in (1, 2, 3) for i in indices):
        raise ValueError("At most 3 Haiku runs (indices 1..3) are allowed.")

    for idx in indices:
        print(f"Starting isolated Haiku run {idx}...", flush=True)
        rec = run_single(f"run_{idx}", idx, model="claude-haiku-5-5", timeout_sec=600)
        print(
            f"Haiku run {idx} finished in {rec['elapsed_seconds']}s | "
            f"isolated={rec['isolation']['isolation_verified']} ({rec['isolation']['n_tool_calls']} tool calls) | "
            f"score={rec['grade']['total_score']}/100 | passed={rec['grade']['passed']}",
            flush=True,
        )
    update_summary()


if __name__ == "__main__":
    main()
