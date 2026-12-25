"""Prepare a pinned corpus: dedupe, split, and carve out held-out evaluation sets.

Outputs in --output-dir:
  train.jsonl            documents available to every training arm
  heldout_risk.jsonl     held-out documents flagged by the keyword filter
  heldout_neutral.jsonl  held-out documents the keyword filter did not flag
  heldout_keyword_decisions.jsonl  raw keyword decisions for the audit
  corpus_manifest.json   dataset, revision, seed, counts, and file hashes

Risk membership comes from the keyword filter, which is independent of the
learned classifier that defines the filtered arms. This avoids grading a filter
with its own labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from apdf.corpus.split import Deduper, assign_split, text_hash
from apdf.filters.keyword import KeywordFilter
from apdf.pipeline import read_decisions, read_documents, run_filter
from apdf.schema import Document
from apdf.taxonomy import resolve_categories


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_hf(args):
    from datasets import load_dataset

    dataset = load_dataset(
        args.hf_dataset, name=args.hf_config, split="train", streaming=True, revision=args.hf_revision
    )
    for index, row in enumerate(dataset):
        text = row.get(args.text_field) or ""
        doc_id = str(row.get("id") or text_hash(text)[:16])
        url = row.get("url") or ""
        source = urlparse(url).netloc or args.hf_dataset
        yield Document(id=doc_id, text=text, source=source, metadata={"row": index})


def write_jsonl(path: Path, documents) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.to_dict(), sort_keys=True) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="local JSONL corpus")
    source.add_argument("--hf-dataset", help="e.g. HuggingFaceFW/fineweb")
    parser.add_argument("--hf-config", default=None, help="e.g. sample-10BT")
    parser.add_argument("--hf-revision", default=None, help="pin a dataset commit for reproducibility")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--heldout-fraction", type=float, default=0.05)
    parser.add_argument("--neutral-max", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    documents = read_documents(args.input) if args.input else iter_hf(args)

    deduper = Deduper()
    counts = {"seen": 0, "too_short": 0, "duplicates": 0, "train": 0, "heldout": 0}
    heldout = []
    with (out / "train.jsonl").open("w", encoding="utf-8") as train_handle:
        for document in documents:
            if args.max_docs is not None and counts["seen"] >= args.max_docs:
                break
            counts["seen"] += 1
            if len(document.text) < args.min_chars:
                counts["too_short"] += 1
                continue
            if not deduper.keep(document):
                counts["duplicates"] += 1
                continue
            if assign_split(document.id, args.seed, args.heldout_fraction) == "heldout":
                heldout.append(document)
                counts["heldout"] += 1
            else:
                train_handle.write(json.dumps(document.to_dict(), sort_keys=True) + "\n")
                counts["train"] += 1

    with tempfile.TemporaryDirectory() as tmp:
        held_path = Path(tmp) / "heldout.jsonl"
        write_jsonl(held_path, heldout)
        run_filter(
            read_documents(held_path),
            output_path=Path(tmp) / "kept.jsonl",
            decisions_path=Path(tmp) / "decisions.jsonl",
            filter_=KeywordFilter(active_categories=resolve_categories(None)),
        )
        shutil.copyfile(Path(tmp) / "decisions.jsonl", out / "heldout_keyword_decisions.jsonl")
        flagged = {d.document_id for d in read_decisions(Path(tmp) / "decisions.jsonl") if not d.keep}

    risk = [d for d in heldout if d.id in flagged]
    neutral = sorted((d for d in heldout if d.id not in flagged), key=lambda d: assign_split(d.id, args.seed + 1, 0.5) + d.id)
    neutral = neutral[: args.neutral_max]
    write_jsonl(out / "heldout_risk.jsonl", risk)
    write_jsonl(out / "heldout_neutral.jsonl", neutral)

    manifest = {
        "dataset": args.hf_dataset or args.input,
        "config": args.hf_config,
        "revision": args.hf_revision,
        "seed": args.seed,
        "heldout_fraction": args.heldout_fraction,
        "counts": {**counts, "heldout_risk": len(risk), "heldout_neutral": len(neutral)},
        "files": {name: sha256_file(out / name) for name in ("train.jsonl", "heldout_risk.jsonl", "heldout_neutral.jsonl", "heldout_keyword_decisions.jsonl")},
        "limitations": [
            "exact deduplication only; near-duplicates may cross the split",
            "risk membership comes from the keyword filter and inherits its errors",
        ],
    }
    (out / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    if len(risk) < 100:
        print(f"warning: only {len(risk)} held-out risk documents; intervals will be wide")


if __name__ == "__main__":
    main()
