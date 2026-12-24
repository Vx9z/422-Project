"""Neural Network (multi-layer perceptron) - required by the project guideline."""
from sklearn.neural_network import MLPClassifier

from models.base import BaseModel


class NeuralNetworkModel(BaseModel):
    name = "Neural Network (MLP)"
    input_kind = "scaled"

    def __init__(self, random_state=42):
        self.model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=2000,
            early_stopping=True,
            random_state=random_state,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
