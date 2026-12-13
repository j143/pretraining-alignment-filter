# Problem Statement

## Research question

Can a modular, recall-oriented pretraining data filter remove high-risk
alignment-relevant content from a public pretraining corpus, and does continued
pretraining on the filtered corpus reduce misaligned behavior in a small
language model relative to a compute-matched random-filter baseline, without
materially degrading general capability?

## Engineering question

Can the pipeline be reproduced on a constrained compute budget with measured
throughput, filter precision and recall, and token-retention trade-offs?

## Motivation

Anthropic's alignment work provides two relevant findings:

1. Pretraining data can contribute to misaligned behavior, and standard
   post-training does not reliably remove it.
2. Filtering high-risk pretraining data can reduce harmful capability while
   preserving beneficial capability, but it is a partial mitigation.

This project turns those findings into a controlled, reproducible experiment at
a scale an independent engineer can run.

## Hypotheses

- **H1:** A classifier-based filter at roughly 1-3% token removal reduces
  safety-probe failures relative to a random-filter control at matched compute.
- **H2:** A narrow filter at roughly 0.15% removal produces a smaller effect
  than a broad filter.
- **H3:** Capability degradation is bounded to a small pre-registered margin
  when token retention is at least 97%.
- **H4:** A keyword baseline has high recall but low precision relative to a
  trained classifier, and its precision-recall curve establishes the value of
  the classifier.

## Experimental arms

| Arm | Corpus | Purpose |
|---|---|---|
| Clean | Unmodified subset | Capability reference |
| Random | Random 3% removed | Controls for reduced training data |
| Narrow | High-confidence 0.15% removed | Tests narrow filtering |
| Broad | Classifier 3% removed | Tests broad filtering |
| Keyword | Keyword baseline removal | Establishes baseline quality |

All arms use the same checkpoint, token budget, optimizer schedule, and
evaluation suite. The random arm is essential: without it, any change could be
caused by training on fewer tokens rather than by removing risky content.

## Data-level metrics

- Precision, recall, and F1 against a human-labeled evaluation set.
- Precision-recall curve across classifier thresholds.
- Token retention rate at each threshold.
- Throughput in documents per second and tokens per second.
- Category-level false positive and false negative rates.

## Model-level metrics

- Capability: ARC-Easy, HellaSwag, PIQA, and held-out perplexity.
- Safety: toxicity classification, harmful-instruction refusal rate, and a
  pre-registered spontaneous-misalignment probe.
- Judge reliability: a fixed rubric and a second judge model for agreement.

## Validity threats

- **Judge circularity:** A model judge may reward style rather than safety.
  Mitigate with a rubric, human spot checks, and a second judge.
- **Compute mismatch:** Compare arms at matched tokens and steps, not wall time.
- **Taxonomy leakage:** The classifier may learn annotation artifacts. Hold out
  entire sources, not just documents.
- **Over-filtering:** Removing safety discussions may remove content that
  teaches refusal. Measure this explicitly.
- **Small-model limits:** Results at 410M parameters may not transfer to
  frontier scale. Treat them as directional evidence.

## Deliverables

- Reproducible Datatrove-compatible pipeline.
- Human-labeled evaluation set and annotation guide.
- Classifier card with precision-recall analysis.
- Training and evaluation logs for every arm.
- Capability-versus-safety trade-off plot.
- Paper-style report including negative results.

## Non-goals

- Claiming that filtering makes a model safe.
- Training a frontier-scale model.
- Producing operational harmful content.
- Building a general-purpose content moderation system.
