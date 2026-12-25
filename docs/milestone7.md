# Milestone 7: Real Corpus, Held-Out Sets, and Leakage Checks

## Why

The synthetic corpus cannot support a result. This milestone prepares a pinned
public corpus and carves out held-out evaluation sets before any arm is built.

## Steps

```bash
pip install -e ".[training]"

python scripts/prepare_corpus.py \
  --hf-dataset HuggingFaceFW/fineweb --hf-config sample-10BT \
  --hf-revision <PINNED_COMMIT_SHA> --max-docs 200000 \
  --output-dir data/corpus

apdf score --documents data/corpus/train.jsonl \
  --classifier outputs/transformer.joblib --output outputs/scores.jsonl

python scripts/build_manifests.py --documents data/corpus/train.jsonl \
  --scores outputs/scores.jsonl \
  --heldout data/corpus/heldout_risk.jsonl data/corpus/heldout_neutral.jsonl \
  --output outputs/arms --tokens 5000000
```

`build_manifests.py` exits with an error if any held-out document appears in
the training split, by id or by normalized text.

## Design choices

- **Pinned revision.** Record the dataset commit so the corpus can be rebuilt.
- **Hash-based split.** A document's split depends only on its id and the seed.
- **Exact deduplication first.** Duplicates cannot straddle the split.
- **Independent risk labels.** Held-out risk documents come from the keyword
  filter, not from the learned classifier that defines the filtered arms.

## Known limitations

- Near-duplicates are not detected and can still cross the split.
- Keyword flags inherit keyword errors, so the risk set is noisy.
- A raw web corpus may contain few risky documents. The script warns when fewer
  than 100 are found, because intervals will be wide.
- The annotated sample used to train the classifier must also be excluded from
  the held-out sets, or classifier training leaks into evaluation.

## Acceptance criteria

- `corpus_manifest.json` records dataset, revision, seed, counts, and file hashes.
- Leakage check passes before any arm is trained.
- Held-out set sizes are reported alongside every perplexity result.
