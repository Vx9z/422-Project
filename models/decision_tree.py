"""Decision Tree - native fit for discrete data and highly interpretable."""
from sklearn.tree import DecisionTreeClassifier

from models.base import BaseModel


class DecisionTreeModel(BaseModel):
    name = "Decision Tree"
    input_kind = "categorical"

    def __init__(self, random_state=42):
        self.model = DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=5,
            random_state=random_state,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
