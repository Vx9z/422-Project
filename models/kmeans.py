"""K-Means clustering - the required unsupervised model."""
from sklearn.cluster import KMeans


class KMeansModel:
    """Unsupervised clustering; does NOT implement the supervised BaseModel
    interface because it has no labels."""

    name = "K-Means Clustering"
    input_kind = "scaled"

    def __init__(self, n_clusters=3, random_state=42):
        self.n_clusters = n_clusters
        self.model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)

    def fit(self, X):
        self.model.fit(X)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def inertia(self):
        return self.model.inertia_
