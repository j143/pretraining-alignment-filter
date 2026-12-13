"""Join documents and annotations into a supervised dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from apdf.annotation.schema import Annotation
from apdf.schema import Document
from apdf.taxonomy import RiskCategory


@dataclass(frozen=True)
class LabeledDocument:
    document_id: str
    text: str
    source: str
    labels: tuple[RiskCategory, ...]


def build_dataset(
    documents: Iterable[Document],
    annotations: Iterable[Annotation],
) -> list[LabeledDocument]:
    document_map = {document.id: document for document in documents}
    annotation_map = {annotation.document_id: annotation for annotation in annotations}
    missing = set(annotation_map) - set(document_map)
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        raise ValueError(f"annotations reference unknown documents: {preview}")

    dataset = []
    for doc_id, annotation in annotation_map.items():
        document = document_map[doc_id]
        dataset.append(
            LabeledDocument(
                document_id=doc_id,
                text=document.text,
                source=document.source,
                labels=annotation.labels,
            )
        )
    return sorted(dataset, key=lambda item: item.document_id)
