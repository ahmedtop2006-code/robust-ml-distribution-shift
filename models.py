"""Model definitions for the five classifiers studied in this project.

Each model is included because it represents a different way of learning a decision boundary:
    * Logistic Regression - linear, probabilistic; a simple, interpretable reference
    * Decision Tree       - axis-aligned rules; can fit complex patterns, high variance
    * Random Forest       - average of many decorrelated trees; lower variance than one tree
    * KNN                 - no training model; predicts from nearby training points (local, distance-based)
    * SVM (RBF kernel)    - maximum-margin, non-linear boundary

Hyperparameters are kept modest on purpose: the goal is a fair, lightly tuned reference,
not the best possible score.
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = ["logistic_regression", "decision_tree", "random_forest", "knn", "svm"]

# Small grids for LIGHT tuning on the validation set (3-4 values of one key hyperparameter each).
PARAM_GRIDS = {
    "logistic_regression": {"C": [0.1, 1.0, 10.0]},
    "decision_tree": {"max_depth": [5, 10, 20, None]},
    "random_forest": {"max_depth": [10, 20, None]},
    "knn": {"n_neighbors": [5, 15, 51]},
    "svm": {"C": [0.1, 1.0, 10.0]},
}


# Hyperparameters selected by light tuning in notebooks/03_baseline_models.ipynb (seed 0, validation ROC-AUC).
# They are kept FIXED in every later phase, so performance changes are never caused by re-tuning.
BASELINE_PARAMS = {
    "logistic_regression": {"C": 1.0},
    "decision_tree": {"max_depth": 5},
    "random_forest": {"max_depth": 20},
    "knn": {"n_neighbors": 51},
    "svm": {"C": 1.0},
}


def make_model(name: str, seed: int, probability: bool = True, **params):
    """Return an unfitted model with fixed defaults, overridden by `params`.

    probability: only used by SVM. SVC does not output probabilities, so they are obtained with
    Platt scaling (sigmoid calibration) fitted by 5-fold cross-validation on the training data
    (CalibratedClassifierCV, ensemble=False). This is slower, so it can be switched off while
    tuning (ROC-AUC then uses the SVM decision function).
    """
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=seed, **params)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed, **params)
    if name == "knn":
        return KNeighborsClassifier(n_jobs=-1, **params)
    if name == "svm":
        svm = SVC(kernel="rbf", random_state=seed, **params)
        if probability:
            return CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False)
        return svm
    raise ValueError(f"Unknown model: {name}")
