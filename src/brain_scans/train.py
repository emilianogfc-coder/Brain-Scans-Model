"""Training and evaluating the classifier.

1. Splits patients into train / validation / test
2. Cross-validates on the training patients, 5 folds, never mixing a patient
    across folds, to get a fair estimate while choosing a model.
3. Trains on train + validation patients and scores once on the untouched test patients.
4. Saves the trained model and the metrics to the artifacts/ folder.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import GroupKFold, cross_val_predict, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

from . import config, data, embeddings, model

TARGET_NAMES = ["no tumor", "tumor"]

def tune_knn(X, y, groups, ks=range(1, 52, 2)):
    """Try each k with 5-fold cross-validation and keep the best."""
    search = GridSearchCV(
        KNeighborsClassifier(metric="cosine"),
        {"n_neighbors": list(ks)},
        cv = GroupKFold(5), scoring="roc_auc", n_jobs=-1,
    )
    search.fit(X, y, groups=groups)
    return search

def evaluate(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "n_slices": int(len(y_true)),
    }

def cv_probabilities(kind, X, y, groups, n_splits = 5, n_neighbors = 11):
    return cross_val_predict(
        model.build_classifier(kind, n_neighbors=n_neighbors), X, y,
        groups=groups, cv=GroupKFold(n_splits), method = "predict_proba", n_jobs=-1,
    )[:, 1]

def choose_threshold(y, prob, target_recall=0.95):
    """Highest threshold that still catches at least `target_recall` of tumor slices."""
    _, recall, thresholds = precision_recall_curve(y, prob)
    return float(thresholds[recall[:-1] >= target_recall].max())

def run(kind: str = "logreg") -> dict:
    df = embeddings.load_embeddings()
    X, y, groups = embeddings.to_arrays(df)

    train_ids, val_ids, test_ids = data.split_patients(groups)
    fit_mask = np.isin(groups, train_ids + val_ids)
    test_mask = np.isin(groups, test_ids)

    print(f"Patients: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test")

    k = 11
    if kind == "knn":
        search = tune_knn(X[fit_mask], y[fit_mask], groups[fit_mask])
        k = search.best_params_["n_neighbors"]
        print(f"Best k: {k} (ROC AUC {search.best_score_:.4f})")

    cv_prob = cv_probabilities(kind, X[fit_mask], y[fit_mask], groups[fit_mask], n_neighbors=k)
    threshold = choose_threshold(y[fit_mask], cv_prob)
    cv_scores = evaluate(y[fit_mask], (cv_prob >= threshold).astype(int), cv_prob)
    print(f"\nThreshold: {threshold:.2f}")
    print(f"\nCross-validation ({kind}): {cv_scores}")

    clf = model.build_classifier(kind, n_neighbors=k).fit(X[fit_mask], y[fit_mask])
    y_pred, y_prob = model.predict(clf, X[test_mask], threshold)
    test_scores = evaluate(y[test_mask], y_pred, y_prob)

    print(f"\nTest set ({len(test_ids)} unseen patients):")
    print(classification_report(y[test_mask], y_pred, target_names=TARGET_NAMES))
    print(f"ROC AUC: {test_scores['roc_auc']}")

    metrics = {
        "model": kind,
        "k": k if kind == "knn" else None,
        "threshold": threshold,
        "cross_validation": cv_scores,
        "test": test_scores,
        "test_patients": test_ids,
    }

    model_path = config.ARTIFACTS_DIR / f"classifier_{kind}.joblib"
    metrics_path = config.ARTIFACTS_DIR / f"metrics_{kind}.json"
    model.save_classifier(clf, model_path)
    metrics_path.write_text(json.dumps(metrics, indent = 2))
    print(f"\nSaved model to {model_path} and metrics to {metrics_path}")
    
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate tumor classifier.")
    parser.add_argument("--model", choices=model.CLASSIFIERS, default="logreg")
    args = parser.parse_args()
    run(args.model)

if __name__ == "__main__":
    main()