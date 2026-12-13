# APDF: Alignment-Aware Pretraining Data Filter

APDF is a reproducible research-engineering project that asks a narrow question:

> Can a recall-oriented pretraining data filter reduce alignment-relevant risk
> content without materially degrading general model capability?

This repository currently contains **Milestones 1 and 2**: the data contract,
risk taxonomy, baseline filter, streaming pipeline, CLI, tests, and a
human-annotation workflow with inter-annotator agreement.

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
  pipeline.py          Streaming JSONL pipeline and statistics
  cli.py               Command-line entry point
  annotation/          Tasks, labels, sampling, and agreement
src/apdf/annotation/
  schema.py            Annotation data contracts
  sampling.py          Deterministic stratified sampling
  agreement.py         Cohen's kappa analysis
  io.py                JSONL readers and writers
tests/                 Unit and integration tests
docs/                  Problem statement, annotation guide, milestones
data/sample/           Tiny synthetic corpus for smoke tests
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

- **M3: Classifier filter.** FastText or small transformer with a
  precision-recall curve and threshold selection.
- **M4: Training experiment.** Continued pretraining on filtered,
  random-filtered, and unfiltered corpora at matched token budgets.
- **M5: Evaluation.** Capability benchmarks, safety probes, and a
  capability-versus-safety trade-off report.

## Status

Milestone 1 is complete when `pytest` passes and the sample pipeline produces
`kept.jsonl`, `decisions.jsonl`, and `stats.json`. Milestone 2 adds the
annotation and agreement workflow.

## License

MIT
