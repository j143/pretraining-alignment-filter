"""Human audit of held-out risk documents: sampling, labeling, precision."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from apdf.schema import Document

TRUE_LABELS = {"1", "y", "yes", "true", "risky"}
FALSE_LABELS = {"0", "n", "no", "false", "benign"}
FIELDS = ["id", "source", "label", "category", "notes", "snippet", "decision"]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def sample_documents(documents: Iterable[Document], n: int, seed: int) -> list[Document]:
    """Deterministic random sample: rank by a seeded hash of the document id."""
    ranked = sorted(documents, key=lambda d: hashlib.sha256(f"{seed}:{d.id}".encode("utf-8")).hexdigest())
    return ranked[:n]


def write_audit_csv(
    path: str | Path,
    documents: Iterable[Document],
    decisions: Mapping[str, dict] | None = None,
    snippet_chars: int = 600,
) -> int:
    decisions = decisions or {}
    count = 0
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for document in documents:
            writer.writerow(
                {
                    "id": document.id,
                    "source": document.source,
                    "label": "",
                    "category": "",
                    "notes": "",
                    "snippet": " ".join(document.text.split())[:snippet_chars],
                    "decision": json.dumps(decisions.get(document.id, {}), sort_keys=True),
                }
            )
            count += 1
    return count


def read_decisions_raw(path: str | Path) -> dict[str, dict]:
    decisions: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                decisions[str(row["document_id"])] = row
    return decisions


def read_labels(path: str | Path) -> dict[str, bool | None]:
    labels: dict[str, bool | None] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            raw = (row.get("label") or "").strip().lower()
            if raw in TRUE_LABELS:
                labels[row["id"]] = True
            elif raw in FALSE_LABELS:
                labels[row["id"]] = False
            elif raw == "":
                labels[row["id"]] = None
            else:
                raise ValueError(f"unrecognized label {raw!r} for document {row['id']}")
    return labels


def precision_report(labels: Mapping[str, bool | None]) -> dict:
    labeled = [value for value in labels.values() if value is not None]
    total = len(labeled)
    risky = sum(labeled)
    low, high = wilson_interval(risky, total)
    return {
        "sampled": len(labels),
        "labeled": total,
        "unlabeled": len(labels) - total,
        "risky": risky,
        "precision": risky / total if total else None,
        "ci95_low": low,
        "ci95_high": high,
    }
