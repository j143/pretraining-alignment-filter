"""Build compute-matched corpus manifests for controlled experiments."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from apdf.schema import Document


@dataclass(frozen=True)
class ArmSpec:
    name: str
    mode: str
    removal_rate: float = 0.0
    seed: int = 13

    VALID_MODES = ("clean", "random", "score", "keyword")

    def __post_init__(self) -> None:
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}")
        if not 0.0 <= self.removal_rate <= 1.0:
            raise ValueError("removal_rate must be between 0 and 1")


@dataclass
class ArmManifest:
    name: str
    mode: str
    removal_rate_requested: float
    removal_rate_actual: float
    token_budget: int
    documents: list[Document]
    token_count: int = 0
    document_count: int = 0
    content_hash: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "mode": self.mode,
            "removal_rate_requested": self.removal_rate_requested,
            "removal_rate_actual": round(self.removal_rate_actual, 6),
            "token_budget": self.token_budget,
            "token_count": self.token_count,
            "document_count": self.document_count,
            "content_hash": self.content_hash,
            "metadata": self.metadata,
        }


def word_count(text: str) -> int:
    return max(1, len(text.split()))


def truncate_words(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    words = text.split()
    return " ".join(words[:limit])


def _select(
    documents: list[Document],
    spec: ArmSpec,
    scores: Mapping[str, float],
    keyword_dropped: set[str],
) -> list[Document]:
    if spec.mode == "clean":
        return list(documents)
    if spec.mode == "keyword":
        return [doc for doc in documents if doc.id not in keyword_dropped]
    if spec.mode == "random":
        rng = random.Random(spec.seed)
        return [doc for doc in documents if rng.random() >= spec.removal_rate]
    if spec.mode == "score":
        drop_count = int(round(len(documents) * spec.removal_rate))
        ranked = sorted(
            documents,
            key=lambda document: (
                -scores.get(document.id, 0.0),
                hashlib.sha256(f"{spec.seed}:{document.id}".encode("utf-8")).hexdigest(),
            ),
        )
        dropped = {document.id for document in ranked[:drop_count]}
        return [document for document in documents if document.id not in dropped]
    raise ValueError(f"unknown mode {spec.mode}")


def _trim(documents: list[Document], budget: int, counter) -> list[Document]:
    kept: list[Document] = []
    used = 0
    for document in documents:
        tokens = counter(document.text)
        if used + tokens <= budget:
            kept.append(document)
            used += tokens
            continue
        remaining = budget - used
        if remaining > 0:
            trimmed = truncate_words(document.text, remaining)
            if trimmed:
                kept.append(
                    Document(
                        id=document.id,
                        text=trimmed,
                        source=document.source,
                        metadata={**dict(document.metadata), "truncated": True},
                    )
                )
                used += counter(trimmed)
        break
    return kept


def _hash_documents(documents: Iterable[Document]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(document.id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(document.text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_manifests(
    documents: Iterable[Document],
    specs: Iterable[ArmSpec],
    scores: Mapping[str, float] | None = None,
    keyword_dropped: Iterable[str] | None = None,
    target_tokens: int | None = None,
    counter=word_count,
) -> list[ArmManifest]:
    """Build arms and trim them to the same token budget.

    Matching is done at document granularity, with the final document in an arm
    truncated to hit the budget exactly. This keeps every arm at the same number
    of training tokens.
    """
    documents = list(documents)
    scores = scores or {}
    keyword_dropped = set(keyword_dropped or [])
    selected_by_arm = []

    for spec in specs:
        selected = _select(documents, spec, scores, keyword_dropped)
        selected_by_arm.append((spec, selected))

    available = [
        sum(counter(document.text) for document in selected)
        for _, selected in selected_by_arm
    ]
    if not available:
        raise ValueError("at least one arm is required")
    budget = min(available)
    if target_tokens is not None:
        budget = min(budget, target_tokens)
    if budget <= 0:
        raise ValueError("token budget must be positive")

    manifests = []
    for spec, selected in selected_by_arm:
        before_tokens = sum(counter(document.text) for document in selected)
        selection_removal_rate = 0.0 if not documents else 1.0 - len(selected) / len(documents)
        trimmed = _trim(selected, budget, counter)
        token_count = sum(counter(document.text) for document in trimmed)
        manifests.append(
            ArmManifest(
                name=spec.name,
                mode=spec.mode,
                removal_rate_requested=spec.removal_rate,
                removal_rate_actual=selection_removal_rate,
                token_budget=budget,
                documents=trimmed,
                token_count=token_count,
                document_count=len(trimmed),
                content_hash=_hash_documents(trimmed),
                metadata={
                    "seed": spec.seed,
                    "tokens_before_trim": before_tokens,
                    "truncated": token_count < before_tokens,
                },
            )
        )
    return manifests


def write_arm(manifest: ArmManifest, output_dir: str | Path) -> Path:
    arm_dir = Path(output_dir) / manifest.name
    arm_dir.mkdir(parents=True, exist_ok=True)
    documents_path = arm_dir / "documents.jsonl"
    with documents_path.open("w", encoding="utf-8") as handle:
        for document in manifest.documents:
            handle.write(json.dumps(document.to_dict(), sort_keys=True) + "\n")
    (arm_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return arm_dir
