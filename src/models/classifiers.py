"""Classifier factory for SVM, MLP, Random Forest, KNN, and Hybrid CNN-SVM."""

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class ScreamClassifierFactory:
    """Creates configured scikit-learn pipelines for scream classification."""

    @staticmethod
    def create(model_name: str = "svm", random_state: int = 42) -> Pipeline:
        """Instantiate a named classifier pipeline."""
        key = model_name.lower().strip()
        if key == "svm":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(C=10.0, kernel="rbf", gamma="scale", probability=True, random_state=random_state)),
                ]
            )
        if key == "mlp":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(128, 64, 32),
                            activation="relu",
                            max_iter=500,
                            early_stopping=False,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
        if key == "rf":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", RandomForestClassifier(n_estimators=150, random_state=random_state)),
                ]
            )
        if key == "knn":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=5)),
                ]
            )
        if key == "hybrid_cnn_svm":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("proj", PCA(n_components=0.95, random_state=random_state)),
                    ("clf", SVC(C=8.0, kernel="rbf", probability=True, random_state=random_state)),
                ]
            )
        raise ValueError(f"Unsupported model name: {model_name}")
