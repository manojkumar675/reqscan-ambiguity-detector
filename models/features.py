"""Shared feature extraction pipeline combining word and character TF-IDF."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

import config
from nlp.preprocessing import clean_text, preprocess_batch


class TextPrepTransformer(BaseEstimator, TransformerMixin):
    """Prepare ``cleaned_text`` and ``processed_text`` columns for ColumnTransformer.

    Accepts either:
    - A ``pd.DataFrame`` already containing ``cleaned_text`` and ``processed_text``
      (used during CV so spaCy runs once without repeating across folds), OR
    - A sequence / Series of raw requirement strings (used during standalone
      inference and unit tests).
    """

    def fit(self, X: Any, y: Any = None) -> "TextPrepTransformer":
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame) and {"cleaned_text", "processed_text"}.issubset(
            X.columns
        ):
            return X[["cleaned_text", "processed_text"]].reset_index(drop=True)

        if isinstance(X, pd.Series):
            texts = X.astype(str).tolist()
        else:
            texts = [str(item) for item in X]

        cleaned = [clean_text(t) for t in texts]
        processed = preprocess_batch(cleaned)
        return pd.DataFrame({"cleaned_text": cleaned, "processed_text": processed})


def build_tfidf_union() -> ColumnTransformer:
    """Create the combined word + character n-gram TF-IDF feature transformer."""
    return ColumnTransformer(
        transformers=[
            (
                "word_tfidf",
                TfidfVectorizer(**config.WORD_TFIDF_PARAMS),
                "processed_text",
            ),
            (
                "char_tfidf",
                TfidfVectorizer(**config.CHAR_TFIDF_PARAMS),
                "cleaned_text",
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def build_classifier_pipeline(classifier: Any) -> Pipeline:
    """Wrap preprocessing, word+char TF-IDF, and classifier into one sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("prep", TextPrepTransformer()),
            ("tfidf", build_tfidf_union()),
            ("clf", classifier),
        ]
    )
