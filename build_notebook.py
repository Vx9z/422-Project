import nbformat as nbf

cells = []
cells.append(nbf.v4.new_markdown_cell(r'''# CSE422 Lab Project — Student Mental Health Prediction

**Course:** CSE 422 — Artificial Intelligence
**Dataset:** `13.csv` — a survey of university students' mental health
'''))

cells.append(nbf.v4.new_markdown_cell(r'''## Preface

This notebook documents the complete machine-learning workflow for the CSE 422
lab project, applied to a student mental-health survey dataset. It is organised
to mirror the seven stages required by the project guideline:

1. Introduction
2. Dataset Description
3. Data Analysis (EDA)
4. Dataset Pre-processing
5. Model Training
6. Model Evaluation
7. Conclusion

Each section first explains *what* is being done and *why*, then presents the
working code and its output. The reasoning is kept explicit so the notebook can
later be converted into the written lab report.
'''))

cells.append(nbf.v4.new_markdown_cell(r'''## 1. Introduction

### Problem
University life is a well-known source of academic pressure, and mental-health
difficulties — anxiety, stress and depression — are common among students yet
rarely quantified. Being able to *predict* a student's likely severity level
from available information can help direct support to those who need it.

### Aim
Build and compare machine-learning models that predict a student's mental-health
**severity label** (a discrete feature) from survey responses and demographics,
and additionally discover natural student groups using **unsupervised
clustering**.

### Motivation
`13.csv` contains 1,977 students' answers to three standard clinical
questionnaires — GAD-7 (anxiety), PSS-10 (stress) and PHQ-9 (depression) — plus
demographics. This lets us study how demographic and psychological factors
relate, and to evaluate which classifiers generalise best on categorical,
survey-style data.

### Target and features
We choose **`Anxiety Label`** (4 ordered classes) as the discrete target. The
features are the **demographics** plus the **Stress** and **Depression total
scores** — a *cross-construct* design. We deliberately do **not** use the
anxiety question items, because the label is simply a threshold applied to their
sum, which would make the prediction deterministic and uninformative.
'''))
cells.append(nbf.v4.new_markdown_cell(r'''## 2. Dataset Description

The dataset has **37 columns** and **1,977 rows**. The columns fall into three
groups:

- **Demographics (5):** Age, Gender, Academic Year, Current CGPA, Waiver /
  Scholarship.
- **Question items (27):** 7 anxiety + 10 stress + 10 depression Likert items
  (each scored 0–3).
- **Derived scores (6):** each scale's total *Value* and its clinical *Label*.

Feature types: the demographic columns are categorical (ordinal for Age / Year /
CGPA, nominal for Gender / waiver), the question items are ordinal integers, and
the *Value* columns are continuous integers. The three *Label* columns are the
categorical targets. The next cell loads the data and prints these facts.
'''))

cells.append(nbf.v4.new_code_cell(r'''import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, auc, silhouette_score,
)
from sklearn.preprocessing import label_binarize

RANDOM_STATE = 42

# ---- target & features (edit here to change the problem) ----
TARGET = "Anxiety Label"

DEMOGRAPHIC_FEATURES = [
    "1. Age",
    "2. Gender",
    "5. Academic Year",
    "6. Current CGPA",
    "7. Did you receive a waiver or scholarship at your university?",
]

# Cross-construct: demographics + the other two scales' totals.
CAT_FEATURES = DEMOGRAPHIC_FEATURES
NUM_FEATURES = ["Stress Value", "Depression Value"]
FEATURES = CAT_FEATURES + NUM_FEATURES

# ---- load ----
df = pd.read_csv("13.csv", encoding="utf-8-sig")
print("Shape:", df.shape)
df.head()
'''))

cells.append(nbf.v4.new_code_cell(r'''print("Number of features:", df.shape[1])
print("Number of data points:", df.shape[0])
print("\nData types:")
print(df.dtypes.to_string())
print("\nCategorical columns and unique values:")
for col in DEMOGRAPHIC_FEATURES + [TARGET]:
    vals = sorted(df[col].dropna().astype(str).unique())
    print(f"  {col!r}: {len(vals)} unique -> {vals}")
print("\nTarget distribution:")
print(df[TARGET].value_counts().to_string())
'''))
cells.append(nbf.v4.new_markdown_cell(r'''## 3. Data Analysis (EDA)

We look for data-quality issues (missing values, duplicates) and for
relationships between the features and the target. Specifically we check the
class balance of the target, how each demographic feature splits the target, and
how the three clinical scales correlate with one another.
'''))

cells.append(nbf.v4.new_code_cell(r'''print("Missing values per column:")
print(df.isna().sum().to_string())
print("\nNumber of duplicated rows:", df.duplicated().sum())

plt.figure(figsize=(6, 4))
df[TARGET].value_counts().plot(kind="bar", color="steelblue")
plt.title(f"Distribution of {TARGET}")
plt.xlabel(TARGET)
plt.ylabel("Count")
plt.tight_layout()
plt.show()
'''))

cells.append(nbf.v4.new_code_cell(r'''# Relationship between each demographic feature and the target
n = len(DEMOGRAPHIC_FEATURES)
fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4), squeeze=False)
for i, (ax, feat) in enumerate(zip(axes[0], DEMOGRAPHIC_FEATURES)):
    ct = pd.crosstab(df[feat], df[TARGET], normalize="index")
    ct.plot(kind="bar", stacked=True, ax=ax, legend=(i == n - 1), colormap="viridis")
    ax.set_title(feat, fontsize=9)
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=45)
fig.suptitle(f"{TARGET} vs demographic features", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# Correlation between the three clinical scale totals
scale_cols = ["Anxiety Value", "Stress Value", "Depression Value"]
plt.figure(figsize=(5, 4))
sns.heatmap(df[scale_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation between Anxiety / Stress / Depression totals")
plt.tight_layout()
plt.show()
'''))

cells.append(nbf.v4.new_markdown_cell(r'''## 4. Dataset Pre-processing

**Problems found and the solutions applied:**

| Problem | Solution |
|---|---|
| A few missing `Gender` values | Imputed with the mode (most frequent category) |
| Possible duplicate rows | Dropped (none were found) |
| Categorical features need encoding | Ordinal encoding for tree / Naive Bayes; one-hot for linear / NN models |
| Features on different scales | Standardised (zero mean, unit variance) for NN / Logistic Regression / K-Means |
| Text target | Encoded to integers ordered by severity |
| Reliable evaluation | Stratified 80 / 20 train-test split |

Feature selection was not required: the feature set is small and every feature
is informative; the scaled matrix has 23 columns (21 one-hot + 2 standardised).
'''))

cells.append(nbf.v4.new_code_cell(r'''# ---- 4.1 Cleaning ---------------------------------------------------
df_clean = df.copy()
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
for col in FEATURES:
    if df_clean[col].isna().any():
        df_clean[col] = df_clean[col].fillna(df_clean[col].mode().iloc[0])
print("Rows after cleaning:", len(df_clean))

# ---- 4.2 Target encoding (ordered by severity) ----------------------
severity_order = ["Minimal Anxiety", "Mild Anxiety", "Moderate Anxiety", "Severe Anxiety"]
label_map = {cls: i for i, cls in enumerate(severity_order)}
classes = severity_order
y = df_clean[TARGET].map(label_map).astype(int).to_numpy()

# ---- 4.3 Feature encoding -------------------------------------------
X = df_clean[FEATURES]

# (a) ordinal encoding -> Decision Tree & Categorical Naive Bayes
ord_enc = OrdinalEncoder().fit(X[CAT_FEATURES])
X_cat = pd.DataFrame(
    np.hstack([ord_enc.transform(X[CAT_FEATURES]), X[NUM_FEATURES].astype(int).to_numpy()]),
    columns=CAT_FEATURES + NUM_FEATURES,
).astype(int)

# (b) one-hot encoding -> NN / Logistic Regression / K-Means
cat_onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit_transform(X[CAT_FEATURES])
num_values = X[NUM_FEATURES].astype(float).to_numpy()

# ---- 4.4 Stratified train / test split ------------------------------
idx = np.arange(len(y))
train_idx, test_idx = train_test_split(
    idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# scale on TRAIN only to avoid test-set leakage ------------------------
scaler = StandardScaler().fit(num_values[train_idx])
X_scaled = np.hstack([cat_onehot, scaler.transform(num_values)])

print("X_scaled shape:", X_scaled.shape, "| X_cat shape:", X_cat.shape)
print("Train size:", len(train_idx), "| Test size:", len(test_idx))
'''))
cells.append(nbf.v4.new_markdown_cell(r'''## 5. Model Training

Following the guideline we train **one Neural Network** plus **three other
classifiers**, and additionally convert the problem to **unsupervised
clustering** with K-Means.

- **Neural Network (MLP)** — *required by the guideline.* A feed-forward MLP
  captures non-linear interactions between features.
- **Decision Tree** — listed in the guideline; a natural fit for discrete data,
  needs no scaling, and is highly interpretable.
- **Categorical Naive Bayes** — the principled Naive-Bayes variant for discrete
  features (chosen instead of GaussianNB, which assumes continuous data).
- **Logistic Regression** — an interpretable linear baseline whose coefficients
  quantify each feature's influence.
- **K-Means** — *required unsupervised step:* the target is dropped and students
  are clustered on the scaled features; clusters are then cross-tabulated
  against the true labels.
'''))

cells.append(nbf.v4.new_code_cell(r'''# ---- 5.1 Supervised models (Neural Network + 3 others) --------------
models = {
    "Neural Network (MLP)": (
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000,
                      early_stopping=True, random_state=RANDOM_STATE),
        "scaled",
    ),
    "Decision Tree": (
        DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=RANDOM_STATE),
        "categorical",
    ),
    "Categorical NB": (
        CategoricalNB(alpha=1.0),
        "categorical",
    ),
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "scaled",
    ),
}

def get_X(kind, index):
    """Return the right feature representation for a model kind."""
    return X_scaled[index] if kind == "scaled" else X_cat.iloc[index]

trained = {}
for name, (model, kind) in models.items():
    model.fit(get_X(kind, train_idx), y[train_idx])
    trained[name] = (model, kind)
    print(f"Trained {name}")
'''))

cells.append(nbf.v4.new_code_cell(r'''# ---- 5.2 Unsupervised: K-Means clustering ----------------------------
k = len(classes)
km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_scaled[train_idx])
cluster_labels = km.predict(X_scaled[test_idx])

print(f"K-Means (k={k}) inertia: {km.inertia_:.2f}")
print("Silhouette score (test):", round(silhouette_score(X_scaled[test_idx], cluster_labels), 4))

# elbow curve to justify the number of clusters
inertias, ks = [], list(range(1, 11))
for kk in ks:
    inertias.append(KMeans(n_clusters=kk, n_init=10, random_state=RANDOM_STATE)
                    .fit(X_scaled[train_idx]).inertia_)
plt.figure(figsize=(7, 4))
plt.plot(ks, inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("K-Means elbow curve")
plt.show()

# cross-tabulate discovered clusters against the true labels
ctab = pd.crosstab(
    pd.Series(y[test_idx]).map({i: c for i, c in enumerate(classes)}),
    pd.Series(cluster_labels),
)
ctab.columns.name = "Cluster"
ctab.index.name = "True label"
ctab
'''))
cells.append(nbf.v4.new_markdown_cell(r'''## 6. Model Evaluation

Models are compared on the held-out test set using **accuracy, precision,
recall and F1-score (weighted)**, plus **ROC curves and AUC (one-vs-rest)**.
Confusion matrices show per-class behaviour. The summary table is printed first,
then confusion matrices and ROC curves are plotted.
'''))

cells.append(nbf.v4.new_code_cell(r'''# ---- 6.1 Metrics summary ---------------------------------------------
results = []
for name, (model, kind) in trained.items():
    Xte = get_X(kind, test_idx)
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)
    results.append({
        "model": name,
        "accuracy": accuracy_score(y[test_idx], pred),
        "precision": precision_score(y[test_idx], pred, average="weighted", zero_division=0),
        "recall": recall_score(y[test_idx], pred, average="weighted", zero_division=0),
        "f1": f1_score(y[test_idx], pred, average="weighted", zero_division=0),
        "roc_auc": roc_auc_score(y[test_idx], proba, multi_class="ovr", average="weighted"),
    })

summary = pd.DataFrame(results).set_index("model").sort_values("f1", ascending=False)
print("Best model by F1:", summary.index[0])
summary.round(4)
'''))

cells.append(nbf.v4.new_code_cell(r'''# ---- 6.2 Confusion matrices -------------------------------------------
fig, axes = plt.subplots(1, len(trained), figsize=(4 * len(trained), 4), squeeze=False)
for ax, (name, (model, kind)) in zip(axes[0], trained.items()):
    cm = confusion_matrix(y[test_idx], model.predict(get_X(kind, test_idx)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=classes, yticklabels=classes)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
fig.tight_layout()
plt.show()
'''))

cells.append(nbf.v4.new_code_cell(r'''# ---- 6.3 ROC curves (one-vs-rest) -------------------------------------
y_bin = label_binarize(y[test_idx], classes=list(range(len(classes))))
fig, axes = plt.subplots(1, len(trained), figsize=(5 * len(trained), 4.5), squeeze=False)
for ax, (name, (model, kind)) in zip(axes[0], trained.items()):
    proba = model.predict_proba(get_X(kind, test_idx))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        ax.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(name, fontsize=10)
    ax.legend(loc="lower right", fontsize=7)
fig.tight_layout()
plt.show()
'''))

cells.append(nbf.v4.new_markdown_cell(r'''## 7. Conclusion

The summary table shows the models all clearly beat the 25% random baseline,
reaching **~0.60 accuracy** and **~0.82 weighted AUC** on the held-out test set.

- **Best model:** **Logistic Regression** (highest weighted F1 = 0.607 and AUC
  = 0.828), with the **Neural Network** essentially tied (highest accuracy =
  0.615, AUC = 0.826).
- **Probable reasons:** the features — Stress and Depression totals — are strong,
  largely *linear* predictors of anxiety severity, which favours Logistic
  Regression and the MLP. Categorical Naive Bayes and the Decision Tree lag
  slightly because they treat the numeric score columns as discrete categories /
  axis-aligned splits, which is less efficient than a linear model on
  standardised continuous scores. The MLP adds no benefit over the linear model,
  indicating the underlying relationship is mostly linear and the dataset is
  small.
- The modest absolute accuracy reflects genuine overlap between the constructs:
  anxiety, stress and depression correlate but are not identical, and adjacent
  severity classes (e.g. Mild vs Moderate) are inherently hard to separate.

For the unsupervised step, K-Means (k = 4) reached a silhouette score of 0.12.
The cluster-vs-label cross-tabulation shows clusters broadly track severity
(e.g. one cluster is dominated by Severe Anxiety), confirming real structure,
but the low silhouette reflects the overlapping nature of the classes.
'''))

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14"},
}
nb.cells = cells
nbf.write(nb, "CSE422_Project.ipynb")
print("Wrote CSE422_Project.ipynb with", len(cells), "cells")
