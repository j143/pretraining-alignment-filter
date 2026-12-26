# Milestone 9: Planted-Risk Experiment

## Question

When a known share of AI-risk documents is mixed into a real web corpus, does
filtering them out reduce what a model learns about that content, compared with
removing the same number of random documents, without hurting neutral text?

## Run

```bash
# 1. Plan only: counts, filter recall, steps, and a time estimate
python scripts/run_experiment.py --corpus-dir data/corpus_scout \
  --output-dir outputs/exp1 --tokens 2000000 --dry-run

# 2. Smoke test: 20 training steps per arm, one seed
python scripts/run_experiment.py --corpus-dir data/corpus_scout \
  --output-dir outputs/pilot --tokens 200000 --seeds 13 --pilot-steps 20

# 3. Read tokens_per_sec from outputs/pilot/runs/seed13/clean/throughput.json,
#    then size the full run
caffeinate -i python scripts/run_experiment.py --corpus-dir data/corpus_scout \
  --output-dir outputs/exp1 --tokens 2000000 --tokens-per-sec <VALUE>
```

Rerunning the same command resumes: finished arms are skipped. Add
`--delete-models` to free disk after each evaluation.

## Arms

- `clean`: no removal.
- `keyword`: removes documents flagged by the taxonomy keyword filter.
- `random`: removes random documents at the keyword filter's removal rate.
- `oracle`: removes exactly the planted documents, an upper bound.

All arms are trimmed to the same word budget.

## Reading the result

The oracle arm shows the largest effect filtering could have. The keyword arm
shows what a realistic filter achieves, including planted documents it misses
and natural documents it removes. A useful filter has a large positive risk
delta over `random` and a neutral delta near zero.

## Limitations

- Planted documents are templated and fictional. Detection is easier than on
  real risky text.
- Training continues from a pretrained checkpoint at a small learning rate.
- Perplexity measures learned text statistics, not behavior.
- Three seeds give a rough spread, not a confidence interval.
