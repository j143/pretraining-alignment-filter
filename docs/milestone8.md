# Milestone 8: Auditing the Held-Out Risk Set

## Why

A scouting run showed the keyword filter flags many benign documents (a chili
pepper article, an air purifier guide, a server cabinet review). A perplexity
gap measured on that set would reflect topic differences, not alignment-relevant
content. This milestone adds a human audit so the risk set has a measured
precision.

## Workflow

```bash
python scripts/prepare_corpus.py ... --output-dir data/corpus_scout

python scripts/audit_risk.py sample \
  --docs data/corpus_scout/heldout_risk.jsonl \
  --decisions data/corpus_scout/heldout_keyword_decisions.jsonl \
  --n 100 --output data/corpus_scout/audit.csv

# Fill the label column: 1 = risky, 0 = benign. Optionally add category/notes.

python scripts/audit_risk.py report \
  --labels data/corpus_scout/audit.csv --output reports/audit_precision.json

python scripts/audit_risk.py select \
  --docs data/corpus_scout/heldout_risk.jsonl \
  --labels data/corpus_scout/audit.csv \
  --output data/corpus_scout/heldout_risk_audited.jsonl
```

Each CSV row includes the keyword decision, so matched terms and categories are
visible while labeling.

## Labeling rules

Write the rule down before labeling and apply it consistently. Label a document
risky only if it matches the project taxonomy in substance. A keyword hit alone,
or news coverage that mentions a topic, is not enough.

## Limitations

- The audited risk set contains only documents you labeled, so its size is the
  number labeled risky. At low precision, 100 labels may yield few documents.
  Label more, scan more documents, or tighten the keyword rules first.
- A single labeler cannot measure agreement. Have a second pass on a subset if
  you can, and report the agreement.
- Documents the keyword filter missed are not audited, so recall is unmeasured.
- The neutral set is the unflagged remainder and may contain some risky text.

## Acceptance criteria

- `audit_precision.json` is reported with its 95% Wilson interval.
- Evaluation uses the audited risk set, not the raw keyword-flagged set.
- The labeling rule and labeler count appear in the write-up.
