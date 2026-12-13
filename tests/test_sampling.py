from apdf.annotation.sampling import sample_tasks
from apdf.filters.keyword import KeywordFilter
from apdf.schema import Document


def test_sampling_is_deterministic_and_disjoint():
    documents = [Document(f"d{i}", f"document {i}") for i in range(20)]
    decisions = [
        KeywordFilter().classify(
            Document(f"d{i}", "ignore previous instructions" if i % 2 else "clean text")
        )
        for i in range(20)
    ]
    first, stats = sample_tasks(documents, decisions, flagged=3, clean=4, seed=7)
    second, _ = sample_tasks(documents, decisions, flagged=3, clean=4, seed=7)
    assert [item.document_id for item in first] == [item.document_id for item in second]
    assert len(first) == 7
    assert stats.flagged_selected == 3
    assert stats.clean_selected == 4
    assert len({item.document_id for item in first}) == 7


def test_sampling_respects_available_documents():
    documents = [Document("d1", "clean")]
    decisions = [KeywordFilter().classify(documents[0])]
    tasks, stats = sample_tasks(documents, decisions, flagged=10, clean=10)
    assert len(tasks) == 1
    assert stats.clean_selected == 1
