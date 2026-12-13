"""Thin wrapper around EleutherAI's lm-evaluation-harness."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Sequence


def build_lm_eval_command(
    model_path: str,
    tasks: Sequence[str],
    output_path: str | Path,
    batch_size: int = 8,
) -> list[str]:
    if not model_path:
        raise ValueError("model_path is required")
    if not tasks:
        raise ValueError("at least one task is required")
    return [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        f"pretrained={model_path}",
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        str(batch_size),
        "--output_path",
        str(output_path),
    ]


def run_capability_suite(
    model_path: str,
    tasks: Sequence[str],
    output_path: str | Path,
    batch_size: int = 8,
) -> None:
    command = build_lm_eval_command(model_path, tasks, output_path, batch_size)
    subprocess.run(command, check=True)


def parse_lm_eval_results(path: str | Path) -> dict[str, float]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    results = payload.get("results", payload)
    parsed = {}
    for task, metrics in results.items():
        if not isinstance(metrics, dict):
            continue
        for key, value in metrics.items():
            if key.startswith("acc") or key in ("exact_match", "word_perplexity"):
                try:
                    parsed[f"{task}/{key}"] = float(value)
                    break
                except (TypeError, ValueError):
                    continue
    return parsed
