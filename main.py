"""Run the complete CSE-422 mental-health prediction pipeline.

Usage (from the project root):
    python main.py

All outputs (metrics CSV + plots) are written to ./output/.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    ELBOW_MAX_K,
    FEATURES,
    K_BEST,
    KMEANS_N_CLUSTERS,
    OUTPUT_DIR,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    USE_FEATURE_SELECTION,
)
from data.loader import load_data
from data.preprocess import Preprocessor, clean_dataframe
from eda.analyze import run_eda
from evaluation import metrics as ev
from models.decision_tree import DecisionTreeModel
from models.kmeans import KMeansModel
from models.logistic_regression import LogisticRegressionModel
from models.naive_bayes import NaiveBayesModel
from models.neural_network import NeuralNetworkModel


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1. Load + clean --------------------------------------------------------
    df = load_data()
    df = clean_dataframe(df, FEATURES, TARGET)
    print(f"[data] {df.shape[0]} rows x {df.shape[1]} cols after cleaning")
    print(f"[data] target = '{TARGET}'")

    # 2. EDA ------------------------------------------------------------------
    run_eda(df, FEATURES, TARGET, OUTPUT_DIR)

    # 3. Stratified train/test split ------------------------------------------
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    print(f"[split] train={len(train_df)}  test={len(test_df)}")

    # 4. Pre-process (fit encoders/scaler on TRAIN only) ----------------------
    prep = Preprocessor(
        FEATURES,
        TARGET,
        use_feature_selection=USE_FEATURE_SELECTION,
        k_best=K_BEST,
    ).fit(df, train_df)
    train = prep.transform(train_df)
    test = prep.transform(test_df)
    classes = prep.target_classes
    print(f"[prep] classes = {classes}")
    print(f"[prep] scaled feature count = {len(prep.scaled_feature_names)}")

    # 5. Supervised models ----------------------------------------------------
    models = [
        NeuralNetworkModel(random_state=RANDOM_STATE),
        DecisionTreeModel(random_state=RANDOM_STATE),
        NaiveBayesModel(),
        LogisticRegressionModel(random_state=RANDOM_STATE),
    ]

    summary_rows, cm_data, roc_data, per_class_parts = [], [], [], []
    for model in models:
        Xtr = train["X_scaled"] if model.input_kind == "scaled" else train["X_cat"]
        Xte = test["X_scaled"] if model.input_kind == "scaled" else test["X_cat"]
        model.fit(Xtr, train["y"])

        m, cm, per_class, y_proba = ev.evaluate_classifier(model, Xte, test["y"], classes)
        m["model"] = model.name
        summary_rows.append(m)
        cm_data.append((model.name, cm))
        if y_proba is not None:
            roc_data.append((model.name, y_proba))
        per_class.insert(0, "model", model.name)
        per_class_parts.append(per_class)

        print(
            f"[eval] {model.name:<24} acc={m['accuracy']:.4f} "
            f"f1={m['f1']:.4f} auc={m['roc_auc']:.4f}"
        )

    summary = (
        pd.DataFrame(summary_rows)
        .set_index("model")
        .sort_values("f1", ascending=False)
    )
    summary.to_csv(OUTPUT_DIR / "metrics_summary.csv")
    print("\n[summary]\n" + summary.round(4).to_string())

    per_class_df = pd.concat(per_class_parts, ignore_index=True)
    per_class_df.to_csv(OUTPUT_DIR / "per_class_metrics.csv", index=False)

    # 6. Plots -----------------------------------------------------------------
    ev.plot_confusion_matrices(cm_data, classes, OUTPUT_DIR / "confusion_matrices.png")
    ev.plot_roc_curves(roc_data, test["y"], classes, OUTPUT_DIR)

    # 7. Unsupervised k-means --------------------------------------------------
    k = KMEANS_N_CLUSTERS or len(classes)
    km = KMeansModel(n_clusters=k, random_state=RANDOM_STATE).fit(train["X_scaled"])
    k_res, ctab = ev.evaluate_kmeans(km, test["X_scaled"], test["y"], classes)
    ctab.to_csv(OUTPUT_DIR / "kmeans_crosstab.csv")
    print(f"\n[kmeans k={k}] silhouette={k_res['silhouette']:.4f}  inertia={k_res['inertia']:.2f}")
    print(ctab.to_string())

    ev.plot_elbow(
        train["X_scaled"],
        OUTPUT_DIR / "kmeans_elbow.png",
        max_k=ELBOW_MAX_K,
        random_state=RANDOM_STATE,
    )

    print(f"\n[Done] all outputs written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
