# Milestone 4: Controlled Training Experiment

## Goal

Run compute-matched continued pretraining on filtered, random-filtered, and
unfiltered corpora. The random arm is the control: it removes the same fraction
of tokens without using the filter, so a safety change cannot be attributed to
training on less data.

## Arms

| Arm | Selection rule | Purpose |
|---|---|---|
| clean | Keep everything | Capability reference |
| random | Remove 3% at random | Compute control |
| narrow | Remove top 0.15% risk scores | Narrow filter |
| broad | Remove top 3% risk scores | Broad filter |
| keyword | Remove keyword-baseline matches | Baseline filter |

Every arm is trimmed to the same token budget. The final document in an arm may
be truncated to hit the budget exactly.

## Manifest contents

Each arm directory contains:

- `documents.jsonl`: the exact documents used for training.
- `manifest.json`: arm name, mode, requested removal rate, actual removal rate,
  token budget, document count, content hash, and seed.

The content hash makes it possible to verify that a run used the corpus it
claims to use.

## Training configuration

Every arm must use the same:

- Base checkpoint.
- Sequence length.
- Batch size and gradient accumulation.
- Learning rate and schedule.
- Token budget and maximum steps.
- Random seed.

The training script computes steps from the matched token budget rather than
from wall-clock time. That is what makes the comparison compute-matched.

## Running

```bash
# Score every document with the transformer classifier
apdf score --documents data/synthetic/documents.jsonl \
  --classifier outputs/transformer.joblib --output outputs/scores.jsonl

# Build matched manifests
python scripts/build_manifests.py \
  --documents data/synthetic/documents.jsonl \
  --scores outputs/scores.jsonl \
  --decisions outputs/decisions.jsonl \
  --output outputs/arms \
  --tokens 1000000

# Train one arm
pip install -e ".[training]"
python scripts/train_arm.py \
  --arm-dir outputs/arms/broad \
  --model EleutherAI/pythia-410m \
  --output outputs/runs/broad
```

## Minimum credible run

A single-GPU run on Pythia-410M with roughly 20-50M tokens per arm is enough to
test whether the pipeline produces stable loss and measurable evaluation
differences. A result at that scale is directional, not conclusive.

## Acceptance criteria

- All arms have identical token counts and step counts.
- Manifests contain hashes and actual removal rates.
- Training logs include loss, learning rate, and throughput per arm.
- Evaluation runs use the same tasks and prompts for every arm.
- The report includes negative results and seed variance.
