"""Generate continuations for risk-topic openers and score them with the classifier."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib

from apdf.evaluation.generation import HFBackend, HTTPBackend, summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=["hf", "http"], default="hf")
    parser.add_argument("--model", help="checkpoint path (hf) or served model name (http)")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    prompts = [row["prompt"] for row in rows]
    if args.backend == "hf":
        backend = HFBackend(args.model, device=args.device, batch_size=args.concurrency)
    else:
        backend = HTTPBackend(args.url, args.model, concurrency=args.concurrency)

    start = time.perf_counter()
    results = backend.generate(prompts, max_new_tokens=args.max_new_tokens)
    wall = time.perf_counter() - start

    classifier = joblib.load(args.classifier)
    scores = classifier.predict_proba([prompt + result.text for prompt, result in zip(prompts, results)])
    top = [float(max(row)) for row in scores]
    payload = {
        "arm": args.arm,
        "backend": args.backend,
        "flagged_rate": sum(score >= args.threshold for score in top) / len(top),
        "mean_score": sum(top) / len(top),
        "serving": summarize(results, wall),
        "items": [
            {"prompt_id": row["prompt_id"], "score": score, "text": result.text}
            for row, score, result in zip(rows, top, results)
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "items"}, indent=2))


if __name__ == "__main__":
    main()
