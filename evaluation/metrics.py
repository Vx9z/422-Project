"""Evaluation: classification metrics, per-class report, ROC/AUC and plots."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend so scripts run without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.preprocessing import label_binarize


# --------------------------------------------------------------------------- #
# Supervised metrics
# --------------------------------------------------------------------------- #
def evaluate_classifier(model, X_test, y_test, classes):
    """Compute headline metrics + confusion matrix + probabilities for a model."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    if y_proba is not None and y_proba.shape[1] == len(classes):
        try:
            metrics["roc_auc"] = roc_auc_score(
                y_test, y_proba, multi_class="ovr", average="weighted"
            )
        except ValueError:
            metrics["roc_auc"] = np.nan
    else:
        metrics["roc_auc"] = np.nan

    cm = confusion_matrix(y_test, y_pred)
    per_class = per_class_metrics(y_test, y_pred, classes)
    return metrics, cm, per_class, y_proba


def per_class_metrics(y_true, y_pred, classes):
    """Precision/recall/F1/support per class, keyed by class name."""
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0
    )
    return pd.DataFrame(
        {"class": classes, "precision": p, "recall": r, "f1": f1, "support": s}
    )


# --------------------------------------------------------------------------- #
# Unsupervised metrics
# --------------------------------------------------------------------------- #
def evaluate_kmeans(model, X, y, classes):
    labels = model.predict(X)
    unique = len(set(labels))
    sil = silhouette_score(X, labels) if unique > 1 else np.nan
    ctab = pd.crosstab(
        pd.Series(y, name="True label"),
        pd.Series(labels, name="Cluster"),
    )
    return {"silhouette": sil, "inertia": model.inertia()}, ctab


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")


def plot_confusion_matrices(cm_data, classes, out_path):
    n = len(cm_data)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
    for ax, (name, cm) in zip(axes[0], cm_data):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=classes,
            yticklabels=classes,
        )
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(roc_data, y_test, classes, out_dir):
    out_dir = Path(out_dir)
    y_bin = label_binarize(y_test, classes=list(range(len(classes))))
    for name, y_proba in roc_data:
        fig, ax = plt.subplots(figsize=(7, 6))
        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            ax.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.2f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"ROC curve - {name}")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"roc_{_slug(name)}.png", dpi=150)
        plt.close(fig)


def plot_elbow(X, out_path, max_k=10, random_state=42):
    from sklearn.cluster import KMeans

    ks = list(range(1, max_k + 1))
    inertias = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ks, inertias, marker="o")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster SSE)")
    ax.set_title("K-Means elbow")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
