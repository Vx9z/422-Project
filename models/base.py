"""Common interface shared by every supervised model."""
from abc import ABC, abstractmethod


class BaseModel(ABC):
    """Uniform contract so the pipeline can run any model identically.

    Subclasses declare which feature representation they expect via
    ``input_kind``:
      * "scaled"      -> one-hot + standardized features
      * "categorical" -> ordinal-encoded features
    """

    name = "BaseModel"
    input_kind = "scaled"

    @abstractmethod
    def fit(self, X, y):
        """Fit the model on training data."""

    @abstractmethod
    def predict(self, X):
        """Return predicted class labels."""

    @abstractmethod
    def predict_proba(self, X):
        """Return per-class probabilities (or None if unsupported)."""
