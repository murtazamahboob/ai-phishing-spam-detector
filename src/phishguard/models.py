"""Classifiers from scratch: multinomial Naive Bayes + logistic regression.

Both models are pure standard-library Python (no NumPy needed at this
scale), deterministic (zero initialisation, fixed epoch count), and
expose predict_proba over the three corpus labels.
"""

from __future__ import annotations

import math

from .corpus import LABELS


def _softmax(scores: list[float]) -> list[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


class MultinomialNB:
    """Multinomial Naive Bayes over token-count vectors, Laplace smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self._log_prior: list[float] = []
        self._log_prob: list[list[float]] = []  # per class, per feature
        self.n_features = 0

    def fit(self, X: list[list[int]], y: list[str]) -> "MultinomialNB":
        self.n_features = len(X[0]) if X else 0
        counts = {lab: [self.alpha] * self.n_features for lab in LABELS}
        totals = {lab: self.alpha * self.n_features for lab in LABELS}
        class_n = {lab: 0 for lab in LABELS}
        for row, lab in zip(X, y):
            class_n[lab] += 1
            for i, c in enumerate(row):
                if c:
                    counts[lab][i] += c
                    totals[lab] += c
        n = len(y)
        self._log_prior = [math.log(class_n[lab] / n) for lab in LABELS]
        self._log_prob = [
            [math.log(counts[lab][i] / totals[lab]) for i in range(self.n_features)]
            for lab in LABELS
        ]
        return self

    def predict_proba_one(self, x: list[int]) -> dict[str, float]:
        scores = []
        for ci in range(len(LABELS)):
            s = self._log_prior[ci]
            lp = self._log_prob[ci]
            for i, c in enumerate(x):
                if c:
                    s += c * lp[i]
            scores.append(s)
        probs = _softmax(scores)
        return dict(zip(LABELS, probs))

    def top_tokens(self, x: list[int], vocabulary: list[str], label: str,
                   k: int = 5) -> list[str]:
        """Tokens in x that most favour `label` over the runner-up class."""
        ci = LABELS.index(label)
        others = [j for j in range(len(LABELS)) if j != ci]
        scored: list[tuple[float, str]] = []
        for i, c in enumerate(x):
            if not c:
                continue
            best_other = max(self._log_prob[j][i] for j in others)
            scored.append((c * (self._log_prob[ci][i] - best_other),
                           vocabulary[i]))
        scored.sort(reverse=True)
        return [tok for gain, tok in scored[:k] if gain > 0]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class LogisticRegressionOvR:
    """One-vs-rest logistic regression trained by full-batch gradient descent."""

    def __init__(self, lr: float = 0.5, epochs: int = 300,
                 l2: float = 0.01) -> None:
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self._w: list[list[float]] = []
        self._b: list[float] = []
        self.n_features = 0

    def fit(self, X: list[list[float]], y: list[str]) -> "LogisticRegressionOvR":
        self.n_features = len(X[0]) if X else 0
        self._w = [[0.0] * self.n_features for _ in LABELS]
        self._b = [0.0] * len(LABELS)
        n = len(X)
        for _ in range(self.epochs):
            grad_w = [[0.0] * self.n_features for _ in LABELS]
            grad_b = [0.0] * len(LABELS)
            for row, lab in zip(X, y):
                for ci, target_lab in enumerate(LABELS):
                    target = 1.0 if lab == target_lab else 0.0
                    z = self._b[ci] + sum(w * v for w, v in zip(self._w[ci], row))
                    err = _sigmoid(z) - target
                    gw = grad_w[ci]
                    for i, v in enumerate(row):
                        if v:
                            gw[i] += err * v
                    grad_b[ci] += err
            for ci in range(len(LABELS)):
                for i in range(self.n_features):
                    grad = grad_w[ci][i] / n + self.l2 * self._w[ci][i]
                    self._w[ci][i] -= self.lr * grad
                self._b[ci] -= self.lr * grad_b[ci] / n
        return self

    def predict_proba_one(self, x: list[float]) -> dict[str, float]:
        raw = []
        for ci in range(len(LABELS)):
            z = self._b[ci] + sum(w * v for w, v in zip(self._w[ci], x))
            raw.append(_sigmoid(z))
        total = sum(raw) or 1.0
        return {lab: raw[i] / total for i, lab in enumerate(LABELS)}


def ensemble_proba(nb: MultinomialNB, lr: LogisticRegressionOvR,
                   counts: list[int], tfidf: list[float]) -> dict[str, float]:
    """Simple average of the two models' probabilities."""
    p_nb = nb.predict_proba_one(counts)
    p_lr = lr.predict_proba_one(tfidf)
    return {lab: 0.5 * (p_nb[lab] + p_lr[lab]) for lab in LABELS}


def predict_label(proba: dict[str, float]) -> str:
    return max(LABELS, key=lambda lab: proba[lab])


# --- metrics ---------------------------------------------------------------

def confusion_matrix(y_true: list[str], y_pred: list[str]) -> dict[str, dict[str, int]]:
    matrix = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    matrix = confusion_matrix(y_true, y_pred)
    per_class: dict[str, dict[str, float]] = {}
    for lab in LABELS:
        tp = matrix[lab][lab]
        fp = sum(matrix[other][lab] for other in LABELS if other != lab)
        fn = sum(matrix[lab][other] for other in LABELS if other != lab)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        per_class[lab] = {"precision": precision, "recall": recall, "f1": f1}
    correct = sum(matrix[lab][lab] for lab in LABELS)
    accuracy = correct / len(y_true) if y_true else 0.0
    majority = max((y_true.count(lab) for lab in LABELS), default=0)
    majority_accuracy = majority / len(y_true) if y_true else 0.0
    return {"accuracy": accuracy, "majority_accuracy": majority_accuracy,
            "per_class": per_class, "confusion": matrix}
