# APDF: Alignment-Aware Pretraining Data Filter

APDF is a reproducible research-engineering project that asks a narrow question:

> Can a recall-oriented pretraining data filter reduce alignment-relevant risk
> content without materially degrading general model capability?

This repository is **Milestone 1**: the data contract, risk taxonomy, a
rule-based baseline filter, a streaming pipeline, a CLI, and tests. It is the
foundation for a controlled experiment comparing filtered and random-filtered
continued pretraining runs.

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

## Repository layout

```text
src/apdf/
  taxonomy.py        Risk categories and matching patterns
  schema.py          Document and decision data contracts
  filters/base.py    Filter protocol
  filters/keyword.py Rule-based baseline filter
  pipeline.py        Streaming JSONL pipeline and statistics
  cli.py             Command-line entry point
tests/               Unit and integration tests
docs/                Problem statement and experiment design
data/sample/         Tiny synthetic corpus for smoke tests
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

- **M2: Evaluation set.** Human-labeled documents, annotation guide, and
  inter-annotator agreement.
- **M3: Classifier filter.** FastText or small transformer with a
  precision-recall curve and threshold selection.
- **M4: Training experiment.** Continued pretraining on filtered,
  random-filtered, and unfiltered corpora at matched token budgets.
- **M5: Evaluation.** Capability benchmarks, safety probes, and a
  capability-versus-safety trade-off report.

## Status

Milestone 1 is complete when `pytest` passes and the sample pipeline produces
`kept.jsonl`, `decisions.jsonl`, and `stats.json`.

## License

MIT
