# APDF: Alignment-Aware Pretraining Data Filter

APDF is a reproducible research-engineering project that asks a narrow question:

> Can a recall-oriented pretraining data filter reduce alignment-relevant risk
> content without materially degrading general model capability?

This repository currently contains **Milestones 1, 2, 3, and 4**: the data
contract, risk taxonomy, baseline filter, streaming pipeline, CLI, tests, a
human-annotation workflow with inter-annotator agreement, two learned classifier
filters, and compute-matched experiment manifests.

## Why this project exists

Anthropic's alignment research found that pretraining data can teach behaviors
that standard post-training does not reliably remove. Their experiments also
showed that filtering high-risk pretraining data can reduce harmful capability
while preserving beneficial capability, but filtering is a partial mitigation,
not a complete solution.

- [Pretraining Data Can Play a Large Role in Misalignment](https://alignment.anthropic.com/2026/pretraining-misalignment/)
- [Enhancing Model Safety through Pretraining Data Filtering](https://alignment.anthropic.com/2025/pretraining-data-filtering/)

The project is intentionally built around a **control**: documents removed by
the filter are compared against the same number of documents removed at random.
Without that control, a safety improvement cannot be separated from simply
training on less data.

## What is implemented now

- A versioned risk taxonomy with six alignment-relevant categories.
- A JSONL document schema and filter-decision schema.
- A deterministic, recall-first keyword and regex filter.
- A streaming pipeline with retention statistics.
- A command-line interface for filtering local corpora.
- Unit tests and GitHub Actions CI.
- A detailed problem statement and experiment plan in `docs/problem_statement.md`.
- A multi-label annotation schema with confidence and notes.
- Deterministic stratified sampling from flagged and clean documents.
- An interactive terminal annotator with resume support.
- Cohen's kappa agreement reports per category and macro average.
- A TF-IDF baseline and a transformer-embedding multi-label classifier.
- Precision, recall, F1, average precision, and removal-rate thresholds.
- Compute-matched corpus manifests for five experimental arms.
- A continued-pretraining script with a shared training plan.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Run the baseline filter on the sample corpus:

```bash
apdf filter \
  --input data/sample/docs.jsonl \
  --output outputs/kept.jsonl \
  --decisions outputs/decisions.jsonl \
  --stats outputs/stats.json
```

Inspect the taxonomy:

```bash
apdf taxonomy
```

## Classifier workflow

Milestone 3 adds two classifiers: a fast TF-IDF baseline and a
transformer-embedding candidate.

```bash
python scripts/make_synthetic_annotations.py

# Fast baseline
apdf train-classifier \
  --documents data/synthetic/documents.jsonl \
  --annotations data/synthetic/annotations.jsonl \
  --model outputs/tfidf.joblib \
  --report outputs/tfidf-report.json

# Transformer candidate
pip install -e ".[transformer]"
apdf train-transformer \
  --documents data/synthetic/documents.jsonl \
  --annotations data/synthetic/annotations.jsonl \
  --model outputs/transformer.joblib \
  --report outputs/transformer-report.json
```

Use a trained classifier as a filter:

```bash
apdf filter --input data/sample/docs.jsonl \
  --output outputs/kept.jsonl \
  --decisions outputs/decisions.jsonl \
  --stats outputs/stats.json \
  --classifier outputs/transformer.joblib --threshold 0.5
```

## Controlled experiment workflow

Milestone 4 adds compute-matched manifests and a training harness:

```bash
apdf score --documents data/synthetic/documents.jsonl \
  --classifier outputs/transformer.joblib --output outputs/scores.jsonl

python scripts/build_manifests.py \
  --documents data/synthetic/documents.jsonl \
  --scores outputs/scores.jsonl \
  --decisions outputs/decisions.jsonl \
  --output outputs/arms \
  --tokens 1000000

pip install -e ".[training]"
python scripts/train_arm.py \
  --arm-dir outputs/arms/broad \
  --model EleutherAI/pythia-410m \
  --output outputs/runs/broad
```

See `docs/milestone4.md` for the arm design and compute-matching rules.

## Annotation workflow

Milestone 2 adds a human-labeling workflow:

```bash
apdf sample --documents data/sample/docs.jsonl \
  --decisions outputs/decisions.jsonl \
  --output outputs/tasks.jsonl --flagged 3 --clean 4

apdf annotate --tasks outputs/tasks.jsonl \
  --annotator alice --output outputs/alice.jsonl

apdf agreement --annotations outputs/alice.jsonl \
  --annotations outputs/bob.jsonl --output outputs/agreement.json
```

See `docs/annotation_guide.md` for category definitions and ambiguity rules.

## Repository layout

```text
src/apdf/
  taxonomy.py          Risk categories and matching patterns
  schema.py            Document and decision data contracts
  filters/base.py      Filter protocol
  filters/keyword.py   Rule-based baseline filter
  filters/classifier.py Learned classifier adapter
  pipeline.py          Streaming JSONL pipeline and statistics
  cli.py               Command-line entry point
  annotation/          Tasks, labels, sampling, and agreement
  classifier/          Dataset, TF-IDF and transformer models, evaluation
  experiment/          Manifests and training-budget planning
src/apdf/annotation/
  schema.py            Annotation data contracts
  sampling.py          Deterministic stratified sampling
  agreement.py         Cohen's kappa analysis
  io.py                JSONL readers and writers
src/apdf/classifier/
  dataset.py           Join documents and annotations
  model.py             TF-IDF plus logistic regression
  transformer.py       Transformer embeddings plus logistic regression
  evaluation.py        Metrics and threshold selection
src/apdf/experiment/
  manifest.py          Compute-matched arm manifests
  training.py          Training plan and step calculation
tests/                 Unit and integration tests
docs/                  Problem statement, annotation guide, milestones
data/sample/           Tiny synthetic corpus for smoke tests
scripts/               Synthetic data, manifest, and training scripts
```

## Design principles

1. **Recall first.** A false negative is more costly than a false positive at
   this stage. The baseline deliberately over-flags and records why.
2. **Decisions are data.** Every kept or dropped document gets a machine-readable
   decision record with matched categories and terms.
3. **Streaming by default.** The pipeline does not load a corpus into memory.
4. **Reproducibility over cleverness.** The baseline is deterministic and has no
   model dependency, so later classifier gains are measurable against it.
5. **Safety is empirical.** The project measures trade-offs; it does not claim
   that filtering makes a model safe.

## Next milestones

- **M5: Evaluation.** Capability benchmarks, safety probes, and a
  capability-versus-safety trade-off report.

## Status

Milestone 1 is complete when `pytest` passes and the sample pipeline produces
`kept.jsonl`, `decisions.jsonl`, and `stats.json`. Milestone 2 adds the
annotation and agreement workflow. Milestone 3 adds the TF-IDF and transformer
classifiers with threshold analysis. Milestone 4 adds compute-matched manifests
and the training harness.

## License

MIT
