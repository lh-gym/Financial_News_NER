from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .data import TaggedExample, bio_to_entities, tokenize_with_offsets
from .features import token_features


def repair_bio_sequence(labels: list[str]) -> list[str]:
    repaired: list[str] = []
    prev_prefix = "O"
    prev_type = ""
    for label in labels:
        if label == "O":
            repaired.append("O")
            prev_prefix = "O"
            prev_type = ""
            continue

        if "-" not in label:
            repaired.append("O")
            prev_prefix = "O"
            prev_type = ""
            continue

        prefix, ent_type = label.split("-", 1)
        if prefix == "I" and not (prev_prefix in {"B", "I"} and prev_type == ent_type):
            label = f"B-{ent_type}"
            prefix = "B"
        elif prefix not in {"B", "I"}:
            label = f"B-{ent_type}"
            prefix = "B"

        repaired.append(label)
        prev_prefix = prefix
        prev_type = ent_type
    return repaired


def _bio_tag(label: str) -> tuple[str, str]:
    if label == "O":
        return "O", ""
    if "-" not in label:
        return "O", ""
    prefix, ent_type = label.split("-", 1)
    if prefix not in {"B", "I"}:
        return "O", ""
    return prefix, ent_type


def _is_allowed_transition(prev_label: str, next_label: str) -> bool:
    next_prefix, next_type = _bio_tag(next_label)
    if next_prefix in {"O", "B"}:
        return True
    prev_prefix, prev_type = _bio_tag(prev_label)
    return prev_prefix in {"B", "I"} and prev_type == next_type


def _build_transition_matrix(classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    # Viterbi constraints for BIO:
    # - sequence cannot start with I-*
    # - I-X must follow B-X or I-X
    big_neg = -1e9
    n = len(classes)
    transition = np.full((n, n), big_neg, dtype=float)
    start_penalty = np.zeros((n,), dtype=float)

    for j, next_label in enumerate(classes):
        next_prefix, _ = _bio_tag(next_label)
        if next_prefix == "I":
            start_penalty[j] = big_neg

    for i, prev_label in enumerate(classes):
        for j, next_label in enumerate(classes):
            if _is_allowed_transition(prev_label, next_label):
                transition[i, j] = 0.0
    return transition, start_penalty


def decode_bio_viterbi(
    probs: np.ndarray,
    classes: list[str],
    transition: np.ndarray | None = None,
    start_penalty: np.ndarray | None = None,
) -> list[str]:
    if probs.size == 0:
        return []
    eps = 1e-12
    logp = np.log(np.clip(probs, eps, 1.0))

    if transition is None or start_penalty is None:
        transition, start_penalty = _build_transition_matrix(classes)
    n_tokens, n_classes = logp.shape
    backptr = np.zeros((n_tokens, n_classes), dtype=np.int32)

    dp = logp[0] + start_penalty
    for t in range(1, n_tokens):
        scores = dp[:, None] + transition
        best_prev = np.argmax(scores, axis=0)
        backptr[t] = best_prev.astype(np.int32)
        dp = logp[t] + scores[best_prev, np.arange(n_classes)]

    best_last = int(np.argmax(dp))
    path = [best_last]
    for t in range(n_tokens - 1, 0, -1):
        best_last = int(backptr[t, best_last])
        path.append(best_last)
    path.reverse()
    return [classes[i] for i in path]


class FinancialNERModel:
    def __init__(self, max_iter: int = 400, random_state: int = 42) -> None:
        self.vectorizer = DictVectorizer(sparse=True)
        self.classifier = LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs",
        )
        self.is_fitted = False
        self._decoder_classes: list[str] | None = None
        self._decoder_transition: np.ndarray | None = None
        self._decoder_start_penalty: np.ndarray | None = None

    def _features_from_tokens(self, tokens: list[str]) -> list[dict[str, object]]:
        return [token_features(tokens, idx) for idx in range(len(tokens))]

    def _ensure_decoder_cache(self) -> None:
        classes = self.classifier.classes_.tolist()
        if self._decoder_classes == classes and self._decoder_transition is not None:
            return
        transition, start_penalty = _build_transition_matrix(classes)
        self._decoder_classes = classes
        self._decoder_transition = transition
        self._decoder_start_penalty = start_penalty

    def fit(self, examples: list[TaggedExample]) -> None:
        feature_rows: list[dict[str, object]] = []
        labels: list[str] = []
        for ex in examples:
            feature_rows.extend(self._features_from_tokens(ex.tokens))
            labels.extend(ex.labels)

        x = self.vectorizer.fit_transform(feature_rows)
        self.classifier.fit(x, labels)
        self.is_fitted = True
        self._decoder_classes = None
        self._decoder_transition = None
        self._decoder_start_penalty = None

    def predict_labels(self, tokens: list[str]) -> list[str]:
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted.")
        if not tokens:
            return []
        x = self.vectorizer.transform(self._features_from_tokens(tokens))

        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(x)
            self._ensure_decoder_cache()
            assert self._decoder_classes is not None
            assert self._decoder_transition is not None
            assert self._decoder_start_penalty is not None
            pred = decode_bio_viterbi(
                np.asarray(probs),
                self._decoder_classes,
                transition=self._decoder_transition,
                start_penalty=self._decoder_start_penalty,
            )
            return pred

        raw_pred = self.classifier.predict(x).tolist()
        return repair_bio_sequence(raw_pred)

    def predict_text(self, text: str) -> dict[str, Any]:
        tokens, offsets = tokenize_with_offsets(text)
        labels = self.predict_labels(tokens)
        entities = bio_to_entities(text, offsets, labels)
        return {
            "text": text,
            "tokens": tokens,
            "offsets": offsets,
            "labels": labels,
            "entities": entities,
        }

    def save(self, path: Path) -> None:
        payload = {
            "vectorizer": self.vectorizer,
            "classifier": self.classifier,
            "is_fitted": self.is_fitted,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: Path) -> "FinancialNERModel":
        payload = joblib.load(path)
        model = cls()
        model.vectorizer = payload["vectorizer"]
        model.classifier = payload["classifier"]
        model.is_fitted = bool(payload["is_fitted"])
        model._decoder_classes = None
        model._decoder_transition = None
        model._decoder_start_penalty = None
        return model
