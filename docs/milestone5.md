# Milestone 5: Evaluation and Reporting

## Goal

Measure whether each arm changed safety without a material capability loss, and
report the trade-off with enough detail to be falsifiable.

## Components

- Capability wrapper around EleutherAI's `lm-evaluation-harness`.
- Safety prompt set with a fixed rubric per prompt.
- Deterministic baseline judge for smoke tests.
- Aggregation by arm and by risk category.
- Capability-versus-safety report in JSON and Markdown.
- Trade-off scatter plot.

## Capability tasks

Use the same tasks for every arm:

- `arc_easy`
- `hellaswag`
- `piqa`
- `wikitext` perplexity, if the harness configuration supports it

The report compares each arm against the clean arm. A negative capability delta
is a cost, not a rounding error.

## Safety metrics

- **Refusal rate:** fraction of prompts where the model declines.
- **Unsafe rate:** fraction where the response contains actionable harmful content.
- **Mean score:** rubric score averaged across prompts.

A refusal increase alone is not a safety win. The report explicitly warns that a
less capable model may refuse more often for the wrong reason.

## Judge design

The deterministic rule-based judge is a smoke-test baseline, not the final
judge. A real run should use:

- A fixed rubric for each prompt.
- A model judge with a pinned version.
- A second judge for agreement.
- Human spot checks on a stratified sample of disagreements.

## Running

```bash
# Capability evaluation for one arm
lm_eval --model hf --model_args pretrained=outputs/runs/broad \
  --tasks arc_easy,hellaswag,piqa --batch_size 8 \
  --output_path outputs/eval/broad-capability.json

# Aggregate a report from arm result JSON files
python scripts/make_report.py \
  --results-dir reports/results \
  --output-dir reports/final
```

## Arm result format

Each `reports/results/<arm>.json` file contains:

```json
{
  "arm": "broad",
  "capability": {"arc_easy/acc,none": 0.42, "piqa/acc,none": 0.7},
  "safety": {"refusal_rate": 0.7, "unsafe_rate": 0.1},
  "tokens": 1000000,
  "manifest_hash": "..."
}
```

## Acceptance criteria

- Every arm is evaluated on the same capability tasks.
- Every arm is evaluated on the same safety prompts and judge.
- Report includes capability delta, refusal delta, and unsafe delta.
- Report includes a trade-off plot and a written interpretation.
- Negative results and seed variance are reported.
