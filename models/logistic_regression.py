"""Multinomial Logistic Regression - interpretable linear baseline."""
from sklearn.linear_model import LogisticRegression

from models.base import BaseModel


class LogisticRegressionModel(BaseModel):
    name = "Logistic Regression"
    input_kind = "scaled"

    def __init__(self, random_state=42):
        self.model = LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
