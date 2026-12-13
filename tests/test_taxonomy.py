import pytest

from apdf.taxonomy import RiskCategory, categories, get_taxonomy, resolve_categories


def test_taxonomy_has_unique_categories():
    assert len(categories()) == len(set(categories()))


def test_every_category_has_patterns():
    for definition in get_taxonomy():
        assert definition.patterns
        assert definition.description


def test_resolve_categories_defaults_to_all():
    assert resolve_categories(None) == categories()


def test_resolve_categories_deduplicates():
    result = resolve_categories(["prompt_injection", "prompt_injection"])
    assert result == (RiskCategory.PROMPT_INJECTION,)


def test_unknown_category_is_rejected():
    with pytest.raises(ValueError, match="Unknown category"):
        resolve_categories(["not_a_category"])
