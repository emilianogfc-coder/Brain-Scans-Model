from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from torch import threshold

from . import config

CLASSIFIERS = ("knn", "logreg")

def build_classifier(kind: str = "logreg", n_neighbors: int = 11):
    if kind == "knn":
        return KNeighborsClassifier(
            n_neighbors = n_neighbors,
            metric = "cosine"
        )

    if kind == "logreg":
        return LogisticRegression(max_iter = 1000)
    
    raise ValueError(f"kind must be one of {CLASSIFIERS}, got {kind!r}")

def save_classifier(clf, path: Path = config.CLASSIFIER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, path)

def load_classifier(path: Path = config.CLASSIFIER_PATH):
    return joblib.load(path)

def predict(clf, X: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, tumor probabilities) for one or more embeddings"""
    X = np.atleast_2d(X)
    prob = clf.predict_proba(X)[:, 1]
    return (prob >= threshold).astype(int), prob