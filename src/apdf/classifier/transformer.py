"""Transformer-embedding classifier for alignment-risk content.

The encoder is a sentence-transformers model. A one-vs-rest logistic regression
head is trained on frozen embeddings. This is cheaper than end-to-end
fine-tuning and gives a clean comparison against the TF-IDF baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from apdf.taxonomy import RiskCategory, categories


@dataclass
class TransformerRiskClassifier:
    """Frozen transformer embeddings plus one-vs-rest logistic regression."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    categories: tuple[RiskCategory, ...] = field(default_factory=categories)
    random_state: int = 13
    threshold: float = 0.5
    embedder: Any = None
    models: dict[str, object] = field(default_factory=dict)

    def _get_embedder(self) -> Any:
        if self.embedder is not None:
            return self.embedder
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install the transformer extras: pip install -e '.[transformer]'"
            ) from exc
        self.embedder = SentenceTransformer(self.model_name)
        return self.embedder

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        embedder = self._get_embedder()
        embeddings = embedder.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def fit(
        self,
        texts: Sequence[str],
        label_sets: Sequence[Iterable[RiskCategory]],
    ) -> "TransformerRiskClassifier":
        if len(texts) != len(label_sets):
            raise ValueError("texts and label_sets must have the same length")
        if not texts:
            raise ValueError("cannot train on an empty dataset")

        embeddings = self._encode(texts)
        self.models = {}
        for category in self.categories:
            target = np.array([1 if category in labels else 0 for labels in label_sets])
            if target.sum() == 0:
                model = DummyClassifier(strategy="constant", constant=0)
            elif target.sum() == len(target):
                model = DummyClassifier(strategy="constant", constant=1)
            else:
                model = LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=self.random_state,
                )
            model.fit(embeddings, target)
            self.models[category.value] = model
        return self

    def _check_fitted(self) -> None:
        if not self.models:
            raise ValueError("classifier is not fitted")

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        self._check_fitted()
        embeddings = self._encode(texts)
        columns = []
        for category in self.categories:
            model = self.models[category.value]
            raw = model.predict_proba(embeddings)
            if raw.shape[1] > 1:
                proba = raw[:, 1]
            else:
                positive = 1 if getattr(model, "classes_", np.array([0]))[0] == 1 else 0
                proba = np.full(raw.shape[0], float(positive))
            columns.append(proba)
        return np.vstack(columns).T

    def predict_labels(
        self,
        texts: Sequence[str],
        threshold: float | None = None,
    ) -> list[tuple[RiskCategory, ...]]:
        threshold = self.threshold if threshold is None else threshold
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        probabilities = self.predict_proba(texts)
        return [
            tuple(
                category
                for category, probability in zip(self.categories, row)
                if probability >= threshold
            )
            for row in probabilities
        ]

    def risk_scores(self, texts: Sequence[str]) -> np.ndarray:
        self._check_fitted()
        return self.predict_proba(texts).max(axis=1)

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "TransformerRiskClassifier":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("file does not contain a TransformerRiskClassifier")
        return model
