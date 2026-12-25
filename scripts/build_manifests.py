"""Build compute-matched experiment manifests from documents and scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apdf.corpus.split import find_leakage
from apdf.experiment.manifest import ArmSpec, build_manifests, write_arm
from apdf.pipeline import read_decisions, read_documents


def read_scores(path: str | Path) -> dict[str, float]:
    scores = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                scores[str(value["document_id"])] = float(value["score"])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", required=True, help="train split from prepare_corpus.py")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--decisions", help="keyword decisions for the keyword arm")
    parser.add_argument("--heldout", nargs="*", default=[], help="held-out JSONL files that must not overlap training")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokens", type=int, default=None)
    args = parser.parse_args()

    documents = list(read_documents(args.documents))
    for path in args.heldout:
        leaks = find_leakage(documents, read_documents(path))
        if leaks["id_overlap"] or leaks["text_overlap"]:
            raise SystemExit(
                f"leakage: {path} overlaps training "
                f"({len(leaks['id_overlap'])} ids, {len(leaks['text_overlap'])} texts)"
            )
    scores = read_scores(args.scores)
    keyword_dropped = set()
    if args.decisions:
        keyword_dropped = {
            decision.document_id
            for decision in read_decisions(args.decisions)
            if not decision.keep
        }
    specs = [
        ArmSpec("clean", "clean"),
        ArmSpec("random", "random", 0.03, seed=13),
        ArmSpec("narrow", "score", 0.0015),
        ArmSpec("broad", "score", 0.03),
        ArmSpec("keyword", "keyword"),
    ]
    manifests = build_manifests(
        documents,
        specs,
        scores=scores,
        keyword_dropped=keyword_dropped,
        target_tokens=args.tokens,
    )
    for manifest in manifests:
        arm_dir = write_arm(manifest, args.output)
        print(json.dumps({"arm": manifest.name, "path": str(arm_dir), **manifest.to_dict()}, indent=2))


if __name__ == "__main__":
    main()
