# Milestone 2: Evaluation Set and Annotation Workflow

## Goal

Create a human-labeled evaluation set that can measure the keyword baseline and
later the classifier. The evaluation set is the measuring instrument for the
entire project.

## Components

- Multi-label annotation schema with confidence and notes.
- Deterministic stratified sampling from flagged and clean documents.
- Interactive terminal annotator with resume support.
- Cohen's kappa agreement report per category and macro average.
- Annotation guide with category definitions and ambiguity rules.

## Workflow

```bash
# 1. Produce decisions with the keyword baseline
apdf filter \
  --input data/sample/docs.jsonl \
  --output outputs/kept.jsonl \
  --decisions outputs/decisions.jsonl \
  --stats outputs/stats.json

# 2. Sample flagged and clean documents
apdf sample \
  --documents data/sample/docs.jsonl \
  --decisions outputs/decisions.jsonl \
  --output outputs/tasks.jsonl \
  --flagged 3 \
  --clean 4

# 3. Label the tasks
apdf annotate \
  --tasks outputs/tasks.jsonl \
  --annotator alice \
  --output outputs/alice.jsonl

# 4. Compare two annotators
apdf agreement \
  --annotations outputs/alice.jsonl \
  --annotations outputs/bob.jsonl \
  --output outputs/agreement.json
```

## Sampling design

The sampler draws from two strata:

- **Flagged:** documents the baseline dropped. These estimate recall and reveal
  false positives.
- **Clean:** documents the baseline kept. These estimate the false-negative rate.

The sample is deterministic for a given seed. Documents are ranked by a hash of
the seed and document id, so adding new documents does not reshuffle the entire
sample.

## Acceptance criteria

- `pytest` passes.
- A 100-document calibration set is labeled by two annotators.
- Macro kappa is reported with per-category breakdown.
- Disagreements are adjudicated and documented.
- The keyword baseline's precision and recall are computed against the
  adjudicated labels.
