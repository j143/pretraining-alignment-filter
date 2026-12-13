# Milestone 3: Learned Classifier Filter

## Goal

Replace the keyword baseline with a learned filter that scores documents
against the six-category risk taxonomy, then choose thresholds that match the
experimental removal rates.

## Two classifiers

The repository includes two models with the same interface:

| Model | Strength | Role |
|---|---|---|
| TF-IDF + logistic regression | Fast, deterministic, no GPU | Baseline and ablation |
| Transformer embeddings + logistic regression | Semantic recall, handles paraphrase | Primary candidate |

The transformer model uses a frozen sentence-transformer encoder and a
one-vs-rest logistic regression head. This is not end-to-end fine-tuning. It is
a deliberate compromise: it captures semantic similarity without requiring a
large labeled corpus or multi-GPU training.

## Why a frozen encoder

Fine-tuning a transformer on a few hundred labels risks overfitting and makes
the result harder to compare against the keyword baseline. Frozen embeddings
give a clean test of whether semantic representation improves recall at the same
label budget. If it does, end-to-end fine-tuning becomes the next experiment,
not the first one.

## Threshold selection

The evaluation report computes the score threshold that removes approximately:

- 0.15% of documents
- 1% of documents
- 3% of documents

These correspond to the narrow and broad filtering regimes. The threshold is
selected on held-out data, then applied unchanged to the corpus.

## Leakage control

Training and evaluation split by source, not by random document. Documents from
the same source share templates, formatting, and vocabulary; a random split
would overstate precision and recall.

## Commands

```bash
python scripts/make_synthetic_annotations.py

# Fast baseline
apdf train-classifier \
  --documents data/synthetic/documents.jsonl \
  --annotations data/synthetic/annotations.jsonl \
  --model outputs/tfidf.joblib \
  --report outputs/tfidf-report.json

# Transformer candidate
apdf train-transformer \
  --documents data/synthetic/documents.jsonl \
  --annotations data/synthetic/annotations.jsonl \
  --model outputs/transformer.joblib \
  --report outputs/transformer-report.json
```

## Acceptance criteria

- Both classifiers train and serialize.
- Evaluation reports per-category precision, recall, F1, and average precision.
- The report includes thresholds for 0.15%, 1%, and 3% removal.
- The CLI can use either model as a filter.
- Tests pass without downloading a model by injecting a fake embedder.
