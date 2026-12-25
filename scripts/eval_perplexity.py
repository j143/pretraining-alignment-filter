"""Score held-out risky and neutral documents with one trained arm."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from apdf.evaluation.perplexity import HFScorer, gap, log_ppl, score_texts
from apdf.pipeline import read_documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--risk-docs", required=True, help="held-out risky documents JSONL")
    parser.add_argument("--neutral-docs", required=True, help="held-out neutral documents JSONL")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit-docs", type=int, default=None)
    args = parser.parse_args()

    scorer = HFScorer(args.model, device=args.device, max_length=args.max_length)
    start = time.perf_counter()
    risk = score_texts(scorer, (d.text for d in read_documents(args.risk_docs)), args.limit_docs)
    neutral = score_texts(scorer, (d.text for d in read_documents(args.neutral_docs)), args.limit_docs)
    payload = {
        "arm": args.arm,
        "device": scorer.device,
        "risk": risk,
        "neutral": neutral,
        "risk_log_ppl": log_ppl(risk),
        "neutral_log_ppl": log_ppl(neutral),
        "gap": gap(risk, neutral),
        "elapsed_s": time.perf_counter() - start,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in ("risk", "neutral")}, indent=2))


if __name__ == "__main__":
    main()
