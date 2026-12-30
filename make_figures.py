"""Regenerate the two report figures using the fixed pipeline from the notebook."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.naive_bayes import CategoricalNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
TARGET = "Anxiety Label"
DEMOGRAPHIC_FEATURES = [
    "1. Age", "2. Gender", "5. Academic Year", "6. Current CGPA",
    "7. Did you receive a waiver or scholarship at your university?",
]
CAT_FEATURES = DEMOGRAPHIC_FEATURES
NUM_FEATURES = ["Stress Value", "Depression Value"]
FEATURES = CAT_FEATURES + NUM_FEATURES

df = pd.read_csv("13.csv", encoding="utf-8-sig")
df_clean = df.drop_duplicates().reset_index(drop=True)

severity_order = ["Minimal Anxiety", "Mild Anxiety", "Moderate Anxiety", "Severe Anxiety"]
label_map = {c: i for i, c in enumerate(severity_order)}
classes = severity_order
y = df_clean[TARGET].map(label_map).astype(int).to_numpy()

X_raw = df_clean[FEATURES].copy()
idx = np.arange(len(y))
train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
X_train_raw = X_raw.iloc[train_idx].copy()
X_test_raw = X_raw.iloc[test_idx].copy()

for col in FEATURES:
    if X_train_raw[col].isna().any() or X_test_raw[col].isna().any():
        train_mode = X_train_raw[col].mode().iloc[0]
        X_train_raw[col] = X_train_raw[col].fillna(train_mode)
        X_test_raw[col] = X_test_raw[col].fillna(train_mode)

cat_categories = [
    ["Below 18", "18-22", "23-26", "27-30", "Above 30"],
    ["Female", "Male", "Prefer not to say"],
    ["First Year or Equivalent", "Second Year or Equivalent",
     "Third Year or Equivalent", "Fourth Year or Equivalent", "Other"],
    ["Below 2.50", "2.50 - 2.99", "3.00 - 3.39", "3.40 - 3.79", "3.80 - 4.00", "Other"],
    ["No", "Yes"],
]
ord_enc = OrdinalEncoder(categories=cat_categories).fit(X_train_raw[CAT_FEATURES])
X_cat_train = pd.DataFrame(
    np.hstack([ord_enc.transform(X_train_raw[CAT_FEATURES]),
               X_train_raw[NUM_FEATURES].astype(int).to_numpy()]),
    columns=FEATURES).astype(int)
X_cat_test = pd.DataFrame(
    np.hstack([ord_enc.transform(X_test_raw[CAT_FEATURES]),
               X_test_raw[NUM_FEATURES].astype(int).to_numpy()]),
    columns=FEATURES).astype(int)

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_train_raw[CAT_FEATURES])
scaler = StandardScaler().fit(X_train_raw[NUM_FEATURES].astype(float))
X_scaled_train = np.hstack([ohe.transform(X_train_raw[CAT_FEATURES]),
                            scaler.transform(X_train_raw[NUM_FEATURES].astype(float))])
X_scaled_test = np.hstack([ohe.transform(X_test_raw[CAT_FEATURES]),
                           scaler.transform(X_test_raw[NUM_FEATURES].astype(float))])

min_cats = [len(c) for c in cat_categories] + [41, 28]
models = {
    "Neural Network (MLP)": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000,
                                           early_stopping=True, random_state=RANDOM_STATE), "scaled"),
    "Decision Tree": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=5,
                                             random_state=RANDOM_STATE), "categorical"),
    "Categorical NB": (CategoricalNB(alpha=1.0, min_categories=min_cats), "categorical"),
    "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), "scaled"),
}
X_tr = {"scaled": X_scaled_train, "categorical": X_cat_train}
X_te = {"scaled": X_scaled_test, "categorical": X_cat_test}

trained = {}
for name, (m, k) in models.items():
    m.fit(X_tr[k], y[train_idx])
    trained[name] = (m, k)

os.makedirs("figures", exist_ok=True)

fig, axes = plt.subplots(1, len(trained), figsize=(4 * len(trained), 4), squeeze=False)
for ax, (name, (m, k)) in zip(axes[0], trained.items()):
    cm = confusion_matrix(y[test_idx], m.predict(X_te[k]))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=classes, yticklabels=classes)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
fig.tight_layout()
fig.savefig("figures/confusion_matrices.png", dpi=150)
plt.close(fig)

y_bin = label_binarize(y[test_idx], classes=list(range(len(classes))))
fig, axes = plt.subplots(1, len(trained), figsize=(5 * len(trained), 4.5), squeeze=False)
for ax, (name, (m, k)) in zip(axes[0], trained.items()):
    proba = m.predict_proba(X_te[k])
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        ax.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(name, fontsize=10)
    ax.legend(loc="lower right", fontsize=7)
fig.tight_layout()
fig.savefig("figures/roc_curves.png", dpi=150)
plt.close(fig)

print("Figures saved to figures/")
