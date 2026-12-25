import pytest

from apdf.corpus.split import Deduper, assign_split, find_leakage, text_hash
from apdf.schema import Document


def doc(doc_id, text):
    return Document(doc_id, text, source="s")


def test_split_is_deterministic():
    assert assign_split("abc", 13, 0.3) == assign_split("abc", 13, 0.3)


def test_split_fraction_is_close():
    heldout = sum(assign_split(f"doc{i}", 13, 0.1) == "heldout" for i in range(5000))
    assert 400 < heldout < 600


def test_invalid_fraction_is_rejected():
    with pytest.raises(ValueError, match="heldout_fraction"):
        assign_split("a", 1, 1.0)


def test_dedupe_ignores_case_and_whitespace():
    deduper = Deduper()
    assert deduper.keep(doc("a", "Hello   World"))
    assert not deduper.keep(doc("b", "hello world"))
    assert deduper.dropped == 1


def test_leakage_detects_id_and_text_overlap():
    train = [doc("a", "alpha text"), doc("b", "beta text")]
    heldout = [doc("a", "different"), doc("c", "BETA   text"), doc("d", "clean")]
    leaks = find_leakage(train, heldout)
    assert leaks["id_overlap"] == ["a"]
    assert leaks["text_overlap"] == ["c"]


def test_no_leakage_when_disjoint():
    leaks = find_leakage([doc("a", "x y")], [doc("b", "z")])
    assert leaks == {"id_overlap": [], "text_overlap": []}


def test_text_hash_is_normalized():
    assert text_hash("A  b") == text_hash("a b")
