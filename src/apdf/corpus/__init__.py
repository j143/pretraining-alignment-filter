"""Corpus preparation: deduplication, deterministic splits, leakage checks."""

from apdf.corpus.split import Deduper, assign_split, find_leakage, text_hash

__all__ = ["Deduper", "assign_split", "find_leakage", "text_hash"]
