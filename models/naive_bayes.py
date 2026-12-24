"""Categorical Naive Bayes - the principled Naive Bayes for discrete features."""
from sklearn.naive_bayes import CategoricalNB

from models.base import BaseModel


class NaiveBayesModel(BaseModel):
    name = "Categorical Naive Bayes"
    input_kind = "categorical"

    def __init__(self):
        self.model = CategoricalNB(alpha=1.0)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
