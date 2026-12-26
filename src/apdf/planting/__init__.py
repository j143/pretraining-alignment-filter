"""Controlled planting of synthetic risk documents into a natural corpus."""

from apdf.planting.builder import PlantedCorpus, build_planted_corpus
from apdf.planting.generator import generate_documents, generate_words

__all__ = ["PlantedCorpus", "build_planted_corpus", "generate_documents", "generate_words"]
