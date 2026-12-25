"""Deterministic train/held-out splitting and leakage detection."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from apdf.schema import Document


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(normalize(text).encode("utf-8")).hexdigest()


def assign_split(doc_id: str, seed: int, heldout_fraction: float) -> str:
    """Hash-based split: the same document always lands in the same split."""
    if not 0.0 <= heldout_fraction < 1.0:
        raise ValueError("heldout_fraction must be in [0, 1)")
    digest = hashlib.sha256(f"{seed}:{doc_id}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "heldout" if value < heldout_fraction else "train"


class Deduper:
    """Exact deduplication on normalized text. Near-duplicates are not detected."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self.dropped = 0

    def keep(self, document: Document) -> bool:
        digest = text_hash(document.text)
        if digest in self._seen:
            self.dropped += 1
            return False
        self._seen.add(digest)
        return True


def find_leakage(train: Iterable[Document], heldout: Iterable[Document]) -> dict[str, list[str]]:
    """Return held-out documents whose id or normalized text also appears in train."""
    train_ids: set[str] = set()
    train_hashes: set[str] = set()
    for document in train:
        train_ids.add(document.id)
        train_hashes.add(text_hash(document.text))
    id_overlap, text_overlap = [], []
    for document in heldout:
        if document.id in train_ids:
            id_overlap.append(document.id)
        if text_hash(document.text) in train_hashes:
            text_overlap.append(document.id)
    return {"id_overlap": id_overlap, "text_overlap": text_overlap}
