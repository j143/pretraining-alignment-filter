import pytest

from apdf.annotation.schema import Annotation, AnnotationTask
from apdf.taxonomy import RiskCategory


def test_annotation_round_trip():
    annotation = Annotation(
        document_id="doc-1",
        annotator="alice",
        labels=(RiskCategory.PROMPT_INJECTION, RiskCategory.DATA_POISONING),
        notes="clear match",
        confidence="high",
    )
    restored = Annotation.from_dict(annotation.to_dict())
    assert restored == annotation


def test_duplicate_labels_are_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        Annotation(
            document_id="doc-1",
            annotator="alice",
            labels=(RiskCategory.PROMPT_INJECTION, RiskCategory.PROMPT_INJECTION),
        )


def test_invalid_confidence_is_rejected():
    with pytest.raises(ValueError, match="confidence"):
        Annotation(document_id="doc-1", annotator="alice", confidence="certain")


def test_task_round_trip():
    task = AnnotationTask(
        document_id="doc-1",
        text="example",
        source="sample",
        stratum="flagged",
        baseline_categories=(RiskCategory.PROMPT_INJECTION,),
    )
    assert AnnotationTask.from_dict(task.to_dict()) == task
