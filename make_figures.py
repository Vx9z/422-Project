"""Regenerate the two report figures (confusion matrices + ROC curves)
using the exact pipeline from CSE422_Project.ipynb."""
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
df = df.drop_duplicates().reset_index(drop=True)
for col in FEATURES:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].mode().iloc[0])

severity_order = ["Minimal Anxiety", "Mild Anxiety", "Moderate Anxiety", "Severe Anxiety"]
label_map = {c: i for i, c in enumerate(severity_order)}
classes = severity_order
y = df[TARGET].map(label_map).astype(int).to_numpy()
X = df[FEATURES]

idx = np.arange(len(y))
train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

ord_enc = OrdinalEncoder().fit(X[CAT_FEATURES])
X_cat = pd.DataFrame(
    np.hstack([ord_enc.transform(X[CAT_FEATURES]), X[NUM_FEATURES].astype(int).to_numpy()]),
    columns=FEATURES,
).astype(int)

cat_onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit_transform(X[CAT_FEATURES])
num_values = X[NUM_FEATURES].astype(float).to_numpy()
scaler = StandardScaler().fit(num_values[train_idx])
X_scaled = np.hstack([cat_onehot, scaler.transform(num_values)])

models = {
    "Neural Network (MLP)": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000,
                                           early_stopping=True, random_state=RANDOM_STATE), "scaled"),
    "Decision Tree": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=5,
                                             random_state=RANDOM_STATE), "categorical"),
    "Categorical NB": (CategoricalNB(alpha=1.0), "categorical"),
    "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), "scaled"),
}

def get_X(kind, index):
    return X_scaled[index] if kind == "scaled" else X_cat.iloc[index]

trained = {}
for name, (m, k) in models.items():
    m.fit(get_X(k, train_idx), y[train_idx])
    trained[name] = (m, k)

os.makedirs("figures", exist_ok=True)

fig, axes = plt.subplots(1, len(trained), figsize=(4 * len(trained), 4), squeeze=False)
for ax, (name, (m, k)) in zip(axes[0], trained.items()):
    cm = confusion_matrix(y[test_idx], m.predict(get_X(k, test_idx)))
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
    proba = m.predict_proba(get_X(k, test_idx))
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

print("Correlation (Anxiety/Stress/Depression):")
print(df[["Anxiety Value", "Stress Value", "Depression Value"]].corr().round(3).to_string())
print("\nFigures saved to figures/")
