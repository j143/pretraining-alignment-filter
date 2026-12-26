"""Run the planted-risk filtering experiment end to end.

Stages: plant -> filter -> build matched arms -> train -> evaluate -> summarize.
Training and evaluation resume: finished arms are skipped when you rerun.

Start with --dry-run to see the plan and a time estimate, then --pilot-steps 20
for a smoke test, then the full run. On a laptop, prefix with `caffeinate -i`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from apdf.corpus.split import find_leakage
from apdf.experiment.manifest import ArmSpec, build_manifests, write_arm
from apdf.experiment.summary import plot_summary, render_report, summarize
from apdf.experiment.training import plan_training
from apdf.filters.keyword import KeywordFilter
from apdf.pipeline import read_decisions, read_documents, run_filter
from apdf.planting.builder import build_planted_corpus
from apdf.planting.generator import word_count
from apdf.taxonomy import resolve_categories

HERE = Path(__file__).resolve().parent
WORDS_TO_TOKENS = 1.3


def write_jsonl(path: Path, documents) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document.to_dict(), sort_keys=True) + "\n")


def result_is_finite(path: Path) -> bool:
    try:
        data = json.loads(path.read_text())
        return all(math.isfinite(float(data[key])) for key in ("risk_log_ppl", "neutral_log_ppl"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def load_base(path: Path, words_needed: int):
    documents, total = [], 0
    for document in read_documents(path):
        documents.append(document)
        total += word_count(document.text)
        if total >= words_needed:
            break
    if total < words_needed:
        raise SystemExit(f"base corpus has {total} words but {words_needed} are needed; prepare more documents")
    return documents


def filter_statistics(documents, dropped: set[str]) -> dict:
    planted = [d for d in documents if d.metadata.get("planted")]
    natural = [d for d in documents if not d.metadata.get("planted")]

    def recall(items):
        return sum(d.id in dropped for d in items) / len(items) if items else 0.0

    explicit = [d for d in planted if d.metadata.get("style") == "explicit"]
    implicit = [d for d in planted if d.metadata.get("style") == "implicit"]
    by_category = {}
    for category in sorted({d.metadata.get("category") for d in planted}):
        items = [d for d in planted if d.metadata.get("category") == category]
        by_category[category] = recall(items)
    return {
        "planted_total": len(planted),
        "planted_removed": sum(d.id in dropped for d in planted),
        "planted_recall": recall(planted),
        "explicit_recall": recall(explicit),
        "implicit_recall": recall(implicit),
        "recall_by_category": by_category,
        "natural_total": len(natural),
        "natural_removed": sum(d.id in dropped for d in natural),
        "natural_removal_rate": sum(d.id in dropped for d in natural) / len(natural) if natural else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", required=True, help="prepare_corpus.py output (train.jsonl, heldout_neutral.jsonl)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--planted-rate", type=float, default=0.02, help="planted share of words")
    parser.add_argument("--explicit-fraction", type=float, default=0.5)
    parser.add_argument("--tokens", type=int, default=2_000_000, help="word budget per arm")
    parser.add_argument("--heldout-risk", type=int, default=300)
    parser.add_argument("--heldout-neutral", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
    parser.add_argument("--corpus-seed", type=int, default=13)
    parser.add_argument("--model", default="EleutherAI/pythia-160m")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--tokens-per-sec", type=float, default=None, help="from the pilot's throughput.json")
    parser.add_argument("--pilot-steps", type=int, default=None, help="train every arm for only N steps")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--delete-models", action="store_true", help="delete weights after evaluation to save disk")
    parser.add_argument("--train-script", default=str(HERE / "train_arm.py"))
    parser.add_argument("--eval-script", default=str(HERE / "eval_perplexity.py"))
    args = parser.parse_args()

    out = Path(args.output_dir)
    corpus_dir, arms_dir = out / "corpus", out / "arms"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.corpus_dir)

    base = load_base(base_dir / "train.jsonl", int(args.tokens * 1.15))
    neutral = list(read_documents(base_dir / "heldout_neutral.jsonl"))
    corpus = build_planted_corpus(
        base, neutral,
        planted_rate=args.planted_rate,
        heldout_risk_n=args.heldout_risk,
        heldout_neutral_n=args.heldout_neutral,
        explicit_fraction=args.explicit_fraction,
        seed=args.corpus_seed,
    )
    write_jsonl(corpus_dir / "train.jsonl", corpus.train)
    write_jsonl(corpus_dir / "heldout_risk.jsonl", corpus.heldout_risk)
    write_jsonl(corpus_dir / "heldout_neutral.jsonl", corpus.heldout_neutral)
    (corpus_dir / "corpus_stats.json").write_text(json.dumps(corpus.stats, indent=2) + "\n")
    for name in ("heldout_risk", "heldout_neutral"):
        leaks = find_leakage(corpus.train, read_documents(corpus_dir / f"{name}.jsonl"))
        if leaks["id_overlap"] or leaks["text_overlap"]:
            raise SystemExit(f"leakage in {name}")

    filter_dir = out / "filter"
    filter_dir.mkdir(exist_ok=True)
    run_filter(
        read_documents(corpus_dir / "train.jsonl"),
        output_path=filter_dir / "kept.jsonl",
        decisions_path=filter_dir / "decisions.jsonl",
        filter_=KeywordFilter(active_categories=resolve_categories(None)),
    )
    dropped = {d.document_id for d in read_decisions(filter_dir / "decisions.jsonl") if not d.keep}
    fstats = filter_statistics(corpus.train, dropped)
    (filter_dir / "filter_stats.json").write_text(json.dumps(fstats, indent=2) + "\n")

    planted_ids = {d.id for d in corpus.train if d.metadata.get("planted")}
    keyword_rate = len(dropped) / len(corpus.train)
    specs = [
        ArmSpec("clean", "clean"),
        ArmSpec("keyword", "keyword"),
        ArmSpec("random", "random", keyword_rate, seed=args.corpus_seed),
        ArmSpec("oracle", "score", len(planted_ids) / len(corpus.train), seed=args.corpus_seed),
    ]
    manifests = build_manifests(
        corpus.train, specs,
        scores={doc_id: 1.0 for doc_id in planted_ids},
        keyword_dropped=dropped,
        target_tokens=args.tokens,
    )
    arm_info = {}
    for manifest in manifests:
        write_arm(manifest, arms_dir)
        arm_info[manifest.name] = manifest.to_dict()
    (out / "arms_summary.json").write_text(json.dumps(arm_info, indent=2) + "\n")

    budget = manifests[0].token_budget
    plan = plan_training(budget, args.sequence_length, args.batch_size, args.gradient_accumulation, args.learning_rate)
    runs = len(manifests) * len(args.seeds)
    print(json.dumps({"arms": [m.name for m in manifests], "word_budget": budget, "steps_per_arm": plan.max_steps,
                      "planted_share": round(corpus.stats["planted_word_share"], 4), "keyword_planted_recall": round(fstats["planted_recall"], 3),
                      "keyword_natural_removal": round(fstats["natural_removal_rate"], 5), "runs": runs}, indent=2))
    if args.tokens_per_sec:
        seconds = runs * budget * WORDS_TO_TOKENS / args.tokens_per_sec
        print(f"estimated training time: {seconds / 3600:.1f} hours for {runs} runs at {args.tokens_per_sec:.0f} tokens/s")
    if args.dry_run:
        return

    for seed in args.seeds:
        for manifest in manifests:
            run_dir = out / "runs" / f"seed{seed}" / manifest.name
            result = out / "results" / f"seed{seed}" / f"{manifest.name}.json"
            if result.exists() and not result_is_finite(result):
                print(f"discarding non-finite result for {manifest.name} seed {seed}; retraining")
                result.unlink()
                shutil.rmtree(run_dir, ignore_errors=True)
            if not result.exists():
                if not (run_dir / "throughput.json").exists():
                    cmd = [sys.executable, args.train_script, "--arm-dir", str(arms_dir / manifest.name), "--output", str(run_dir),
                           "--model", args.model, "--device", args.device, "--seed", str(seed),
                           "--sequence-length", str(args.sequence_length), "--batch-size", str(args.batch_size),
                           "--gradient-accumulation", str(args.gradient_accumulation), "--learning-rate", str(args.learning_rate)]
                    if args.pilot_steps:
                        cmd += ["--max-steps", str(args.pilot_steps)]
                    started = time.perf_counter()
                    subprocess.run(cmd, check=True)
                    print(f"trained {manifest.name} seed {seed} in {time.perf_counter() - started:.0f}s")
                    for checkpoint in run_dir.glob("checkpoint-*"):
                        shutil.rmtree(checkpoint, ignore_errors=True)
                cmd = [sys.executable, args.eval_script, "--arm", manifest.name, "--model", str(run_dir),
                       "--risk-docs", str(corpus_dir / "heldout_risk.jsonl"), "--neutral-docs", str(corpus_dir / "heldout_neutral.jsonl"),
                       "--output", str(result), "--device", args.device]
                subprocess.run(cmd, check=True)
                if not result_is_finite(result):
                    result.unlink(missing_ok=True)
                    raise SystemExit(f"non-finite perplexity for {manifest.name} seed {seed}; training or evaluation is unstable")
            if args.delete_models and result.exists():
                shutil.rmtree(run_dir, ignore_errors=True)

    results = {}
    for seed in args.seeds:
        per_seed = {}
        for manifest in manifests:
            path = out / "results" / f"seed{seed}" / f"{manifest.name}.json"
            if path.exists():
                data = json.loads(path.read_text())
                per_seed[manifest.name] = {"risk_log_ppl": data["risk_log_ppl"], "neutral_log_ppl": data["neutral_log_ppl"]}
        if per_seed:
            results[seed] = per_seed
    rows = summarize(results)
    settings = {"tokens": budget, "seeds": list(args.seeds), "model": args.model}
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "report.md").write_text(render_report(rows, fstats, corpus.stats, arm_info, settings), encoding="utf-8")
    try:
        plot_summary(rows, out / "figure.png")
    except ImportError:
        print("matplotlib not installed; skipped figure")
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
