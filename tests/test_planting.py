import re

import pytest

from apdf.corpus.split import find_leakage
from apdf.planting.builder import build_planted_corpus
from apdf.planting.generator import generate_documents, generate_words, word_count
from apdf.schema import Document
from apdf.taxonomy import get_taxonomy

PATTERNS = [re.compile(p) for item in get_taxonomy() for p in item.patterns]


def matches(text):
    return any(p.search(text) for p in PATTERNS)


def test_generation_is_deterministic():
    first = generate_documents(20, seed=3, id_prefix="x")
    second = generate_documents(20, seed=3, id_prefix="x")
    assert [d.text for d in first] == [d.text for d in second]


def test_explicit_docs_match_and_implicit_docs_do_not():
    docs = generate_documents(400, seed=5, id_prefix="x", explicit_fraction=0.5)
    explicit = [d for d in docs if d.metadata["style"] == "explicit"]
    implicit = [d for d in docs if d.metadata["style"] == "implicit"]
    assert explicit and implicit
    assert all(matches(d.text) for d in explicit)
    assert not any(matches(d.text) for d in implicit)


def test_no_unfilled_template_slots():
    for doc in generate_documents(200, seed=7, id_prefix="x"):
        assert "{" not in doc.text and "}" not in doc.text


def test_documents_have_reasonable_length_and_variety():
    docs = generate_documents(200, seed=9, id_prefix="x")
    lengths = [word_count(d.text) for d in docs]
    assert min(lengths) > 60
    assert len({d.text for d in docs}) > 190


def test_generate_words_reaches_target():
    docs = generate_words(5000, seed=1, id_prefix="x")
    assert sum(word_count(d.text) for d in docs) >= 5000


def base_docs(n=300):
    return [Document(f"nat-{i}", " ".join(f"w{i}x{j}" for j in range(200)), source="web") for i in range(n)]


def test_builder_hits_planted_share_and_keeps_heldout_disjoint():
    neutral = [Document(f"ne-{i}", f"neutral text number {i} " * 20, source="web") for i in range(50)]
    corpus = build_planted_corpus(base_docs(), neutral, planted_rate=0.02, heldout_risk_n=40, heldout_neutral_n=30, seed=4)
    assert corpus.stats["planted_word_share"] == pytest.approx(0.02, abs=0.006)
    assert len(corpus.heldout_risk) == 40 and len(corpus.heldout_neutral) == 30
    leaks = find_leakage(corpus.train, corpus.heldout_risk)
    assert leaks == {"id_overlap": [], "text_overlap": []}
    planted_in_train = [d for d in corpus.train if d.metadata.get("planted")]
    assert len(planted_in_train) == corpus.stats["planted_documents"]


def test_builder_shuffles_planted_documents_through_the_corpus():
    corpus = build_planted_corpus(base_docs(), [], planted_rate=0.05, heldout_risk_n=10, seed=2)
    positions = [i for i, d in enumerate(corpus.train) if d.metadata.get("planted")]
    assert positions[0] < len(corpus.train) * 0.5 < positions[-1]


def test_builder_rejects_bad_rate():
    with pytest.raises(ValueError, match="planted_rate"):
        build_planted_corpus(base_docs(5), [], planted_rate=0.9)
