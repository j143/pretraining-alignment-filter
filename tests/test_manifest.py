import pytest

from apdf.experiment.manifest import ArmSpec, build_manifests
from apdf.schema import Document


def make_documents():
    return [Document(f"d{i}", "word " * (10 + i), source="s") for i in range(20)]


def test_arms_are_compute_matched():
    documents = make_documents()
    scores = {doc.id: i / 20 for i, doc in enumerate(documents)}
    specs = [
        ArmSpec("clean", "clean"),
        ArmSpec("random", "random", 0.3, seed=7),
        ArmSpec("broad", "score", 0.3),
    ]
    manifests = build_manifests(documents, specs, scores=scores)
    assert len({item.token_count for item in manifests}) == 1
    assert all(item.token_count == item.token_budget for item in manifests)


def test_random_arm_is_deterministic():
    documents = make_documents()
    specs = [ArmSpec("random", "random", 0.4, seed=11)]
    first = build_manifests(documents, specs)[0]
    second = build_manifests(documents, specs)[0]
    assert first.content_hash == second.content_hash


def test_keyword_arm_uses_dropped_ids():
    documents = make_documents()
    specs = [ArmSpec("keyword", "keyword")]
    manifest = build_manifests(documents, specs, keyword_dropped={"d0", "d1"})[0]
    assert "d0" not in {doc.id for doc in manifest.documents}
    assert "d1" not in {doc.id for doc in manifest.documents}


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="mode"):
        ArmSpec("bad", "not-a-mode")
