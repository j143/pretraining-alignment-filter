"""Deterministic stratified sampling for human annotation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

from apdf.annotation.schema import AnnotationTask
from apdf.schema import Document, FilterDecision


def _sort_key(document_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{document_id}".encode("utf-8")).hexdigest()


def _task(document: Document, stratum: str, decision: FilterDecision | None) -> AnnotationTask:
    return AnnotationTask(
        document_id=document.id,
        text=document.text,
        source=document.source,
        stratum=stratum,
        baseline_categories=decision.categories if decision else (),
        metadata={"baseline_keep": decision.keep if decision else None},
    )


@dataclass
class SamplingStats:
    flagged_available: int = 0
    clean_available: int = 0
    flagged_selected: int = 0
    clean_selected: int = 0


def sample_tasks(
    documents: Iterable[Document],
    decisions: Iterable[FilterDecision],
    flagged: int = 50,
    clean: int = 50,
    seed: int = 13,
) -> tuple[list[AnnotationTask], SamplingStats]:
    """Sample flagged and clean documents without overlap.

    Sampling is deterministic for a given seed. Documents are ranked by a hash
    of seed and document id, not by corpus order, so adding new documents does
    not completely reshuffle an existing sample.
    """
    if flagged < 0 or clean < 0:
        raise ValueError("flagged and clean sample sizes must be non-negative")

    decision_map = {decision.document_id: decision for decision in decisions}
    flagged_docs: list[Document] = []
    clean_docs: list[Document] = []

    for document in documents:
        decision = decision_map.get(document.id)
        if decision is None:
            continue
        if decision.keep:
            clean_docs.append(document)
        else:
            flagged_docs.append(document)

    flagged_docs.sort(key=lambda item: _sort_key(item.id, seed))
    clean_docs.sort(key=lambda item: _sort_key(item.id, seed))

    selected_flagged = flagged_docs[:flagged]
    selected_clean = clean_docs[:clean]
    tasks = [
        _task(document, "flagged", decision_map.get(document.id))
        for document in selected_flagged
    ] + [
        _task(document, "clean", decision_map.get(document.id))
        for document in selected_clean
    ]

    stats = SamplingStats(
        flagged_available=len(flagged_docs),
        clean_available=len(clean_docs),
        flagged_selected=len(selected_flagged),
        clean_selected=len(selected_clean),
    )
    return tasks, stats
