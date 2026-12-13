"""TF-IDF plus one-vs-rest logistic regression risk classifier."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from apdf.taxonomy import RiskCategory, categories


@dataclass
class TfidfRiskClassifier:
    """Multi-label risk classifier with a shared TF-IDF feature space."""

    categories: tuple[RiskCategory, ...] = field(default_factory=categories)
    max_features: int = 50_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 1
    random_state: int = 13
    threshold: float = 0.5
    vectorizer: TfidfVectorizer | None = None
    models: dict[str, object] = field(default_factory=dict)

    def fit(self, texts: Sequence[str], label_sets: Sequence[Iterable[RiskCategory]]) -> "TfidfRiskClassifier":
        if len(texts) != len(label_sets):
            raise ValueError("texts and label_sets must have the same length")
        if not texts:
            raise ValueError("cannot train on an empty dataset")

        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self.min_df,
            sublinear_tf=True,
            strip_accents="unicode",
            lowercase=True,
        )
        matrix = self.vectorizer.fit_transform(texts)
        self.models = {}

        for category in self.categories:
            target = np.array([1 if category in labels else 0 for labels in label_sets])
            if target.sum() == 0:
                model = DummyClassifier(strategy="constant", constant=0)
            elif target.sum() == len(target):
                model = DummyClassifier(strategy="constant", constant=1)
            else:
                model = LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=self.random_state,
                    solver="liblinear",
                )
            model.fit(matrix, target)
            self.models[category.value] = model
        return self

    def _check_fitted(self) -> None:
        if self.vectorizer is None or not self.models:
            raise ValueError("classifier is not fitted")

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n_documents, n_categories) probability matrix."""
        self._check_fitted()
        matrix = self.vectorizer.transform(texts)
        columns = []
        for category in self.categories:
            model = self.models[category.value]
            if hasattr(model, "predict_proba"):
                raw = model.predict_proba(matrix)
                if raw.shape[1] > 1:
                    proba = raw[:, 1]
                else:
                    positive = 1 if getattr(model, "classes_", np.array([0]))[0] == 1 else 0
                    proba = np.full(raw.shape[0], float(positive))
            else:
                proba = model.predict(matrix)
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
        """Return the maximum category probability for each document."""
        self._check_fitted()
        return self.predict_proba(texts).max(axis=1)

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "TfidfRiskClassifier":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("file does not contain a TfidfRiskClassifier")
        return model
