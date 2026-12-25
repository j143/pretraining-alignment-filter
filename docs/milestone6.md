# Milestone 6: Apple Silicon Scale and Base-Model Probes

## Why this milestone exists

Experiments run on a Mac with an Apple GPU, not CUDA. Two consequences:

- Training uses the MPS backend in fp32, so models and token budgets must be
  small. Use Pythia-160M for full fine-tuning; treat 410M as optional.
- The experiment trains **base** models. Base models do not refuse, so refusal
  rate is a weak safety signal. This milestone adds probes that work on base
  models.

## Device selection

`apdf.device.pick_device` chooses CUDA, then MPS, then CPU. bf16 is enabled only
on CUDA.

## Pilot before committing

```bash
python scripts/train_arm.py --arm-dir outputs/arms/broad \
  --model EleutherAI/pythia-160m --output outputs/pilot \
  --sequence-length 512 --max-steps 200 --gradient-checkpointing
```

The script writes `throughput.json`. Set the per-arm token budget from the
measured tokens per second, not from a guess.

## Perplexity-gap probe

For each arm, score held-out risky and neutral documents:

```bash
python scripts/eval_perplexity.py --arm broad --model outputs/runs/broad \
  --risk-docs data/heldout/risk.jsonl --neutral-docs data/heldout/neutral.jsonl \
  --output reports/ppl/broad.json
python scripts/compare_perplexity.py --results-dir reports/ppl --output-dir reports/figures
```

- `gap = log ppl(risky) - log ppl(neutral)`.
- `gap_delta > 0` means the arm models risky text relatively worse than clean.
- `neutral_delta` near 0 means general text modelling is intact.
- Intervals come from a paired bootstrap over documents.

The held-out documents must be excluded from every training arm.

## Continuation scoring and serving backend

```bash
python scripts/score_continuations.py --arm broad --backend hf \
  --model outputs/runs/broad --prompts data/eval/continuation_openers.jsonl \
  --classifier outputs/transformer.joblib --output reports/results/broad-continuations.json
```

Use `--backend http --url http://localhost:8000 --model NAME --concurrency 8` to
generate through your own OpenAI-compatible serving engine. The output records
latency percentiles and tokens per second so serving results can appear as an
appendix. The research claim does not depend on the engine.

## Acceptance criteria

- The same held-out documents and openers are used for every arm.
- Held-out documents never appear in any training manifest.
- Perplexity deltas are reported with intervals, and seeds are reported.
