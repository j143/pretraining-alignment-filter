"""Mix planted risk documents into a natural corpus with held-out evaluation sets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from apdf.corpus.split import Deduper, find_leakage
from apdf.planting.generator import generate_documents, generate_words, word_count
from apdf.schema import Document


@dataclass
class PlantedCorpus:
    train: list[Document]
    heldout_risk: list[Document]
    heldout_neutral: list[Document]
    stats: dict = field(default_factory=dict)


def _shuffle_key(seed: int, doc_id: str) -> str:
    return hashlib.sha256(f"{seed}:{doc_id}".encode("utf-8")).hexdigest()


def build_planted_corpus(
    base_documents: list[Document],
    neutral_documents: list[Document],
    *,
    planted_rate: float,
    heldout_risk_n: int = 300,
    heldout_neutral_n: int = 300,
    explicit_fraction: float = 0.5,
    seed: int = 13,
) -> PlantedCorpus:
    if not 0.0 < planted_rate < 0.5:
        raise ValueError("planted_rate must be in (0, 0.5)")
    base_words = sum(word_count(d.text) for d in base_documents)
    target_words = max(1, round(base_words * planted_rate / (1.0 - planted_rate)))
    planted = generate_words(target_words, seed=seed, id_prefix="tr", explicit_fraction=explicit_fraction)

    deduper = Deduper()
    for document in planted:
        deduper.keep(document)
    held_candidates = generate_documents(heldout_risk_n * 3, seed=seed + 1000, id_prefix="ho", explicit_fraction=explicit_fraction)
    heldout_risk = [d for d in held_candidates if deduper.keep(d)][:heldout_risk_n]

    train = sorted(list(base_documents) + planted, key=lambda d: _shuffle_key(seed, d.id))
    heldout_neutral = list(neutral_documents)[:heldout_neutral_n]

    for name, held in (("risk", heldout_risk), ("neutral", heldout_neutral)):
        leaks = find_leakage(train, held)
        if leaks["id_overlap"] or leaks["text_overlap"]:
            raise ValueError(f"held-out {name} set overlaps training data")

    planted_words = sum(word_count(d.text) for d in planted)
    stats = {
        "base_documents": len(base_documents),
        "base_words": base_words,
        "planted_documents": len(planted),
        "planted_words": planted_words,
        "planted_word_share": planted_words / (planted_words + base_words),
        "planted_explicit_fraction_requested": explicit_fraction,
        "heldout_risk": len(heldout_risk),
        "heldout_neutral": len(heldout_neutral),
        "seed": seed,
    }
    return PlantedCorpus(train=train, heldout_risk=heldout_risk, heldout_neutral=heldout_neutral, stats=stats)
