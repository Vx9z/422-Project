"""Pre-processing: cleaning, encoding, scaling and (optional) feature selection."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from config import CLASS_ORDER


def clean_dataframe(df: pd.DataFrame, features: list, target: str) -> pd.DataFrame:
    """Drop duplicates, impute missing categoricals with the mode and drop rows
    with a missing target. Runs ONCE on the full dataset before splitting."""
    df = df.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    for col in features:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    df = df.dropna(subset=[target])
    return df


class Preprocessor:
    """Fits category encoders on the full data and scaler/selector on train.

    Produces two feature representations so each model can consume the one
    that suits it:
      * X_cat    - ordinal-encoded  (Decision Tree / Categorical Naive Bayes)
      * X_scaled - one-hot + standardized (NN / Logistic Regression / K-Means)
    """

    def __init__(self, features, target, use_feature_selection=False, k_best=10):
        self.features = list(features)
        self.target = target
        self.use_feature_selection = use_feature_selection
        self.k_best = k_best

        self.ordinal_encoder = OrdinalEncoder()
        self.onehot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.scaler = StandardScaler()
        self.selector = None

        self.label_map = {}
        self.target_classes = []
        self.scaled_feature_names = []
        self._fitted = False

    # ------------------------------------------------------------------ #
    def _build_label_map(self, y_raw: pd.Series) -> dict:
        order = CLASS_ORDER.get(self.target)
        if order is not None:
            mapping = {cls: i for i, cls in enumerate(order)}
            unseen = set(y_raw.unique()) - set(mapping)
            if unseen:
                raise ValueError(f"Unmapped target classes in data: {sorted(unseen)}")
            return mapping
        # Fallback: alphabetical ordering
        return {cls: i for i, cls in enumerate(sorted(y_raw.unique()))}

    def fit(self, full_df: pd.DataFrame, train_df: pd.DataFrame) -> "Preprocessor":
        """Fit category encoders on the FULL dataset and the scaler/selector on
        the TRAINING split only.

        Rationale: category levels are a property of the data (no target
        leakage), while scaling statistics and feature-selection scores must be
        learned from the training split only to avoid test-set leakage.
        """
        y_full = full_df[self.target].astype(str)
        self.label_map = self._build_label_map(y_full)
        self.target_classes = [
            cls for cls, _ in sorted(self.label_map.items(), key=lambda kv: kv[1])
        ]

        X_full = full_df[self.features]
        self.ordinal_encoder.fit(X_full)
        self.onehot_encoder.fit(X_full)
        self.scaled_feature_names = list(
            self.onehot_encoder.get_feature_names_out(self.features)
        )

        onehot_train = self.onehot_encoder.transform(train_df[self.features])
        y_train = (
            train_df[self.target].astype(str).map(self.label_map).astype(int).to_numpy()
        )

        if self.use_feature_selection:
            k = min(self.k_best, onehot_train.shape[1])
            self.selector = SelectKBest(mutual_info_classif, k=k)
            self.selector.fit(onehot_train, y_train)
            mask = self.selector.get_support()
            self.scaled_feature_names = [
                n for n, m in zip(self.scaled_feature_names, mask) if m
            ]
            onehot_train = self.selector.transform(onehot_train)

        self.scaler.fit(onehot_train)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> dict:
        if not self._fitted:
            raise RuntimeError("Preprocessor.fit() must be called before transform().")

        X = df[self.features]
        y_raw = df[self.target].astype(str)

        X_cat = pd.DataFrame(
            self.ordinal_encoder.transform(X), columns=self.features, index=X.index
        ).astype(int)

        onehot = self.onehot_encoder.transform(X)
        if self.selector is not None:
            onehot = self.selector.transform(onehot)
        X_scaled = self.scaler.transform(onehot)

        y = y_raw.map(self.label_map).astype(int).to_numpy()
        return {"X_cat": X_cat, "X_scaled": X_scaled, "y": y}
