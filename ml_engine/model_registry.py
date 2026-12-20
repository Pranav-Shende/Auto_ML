from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC


def get_models(task_type: str, mode: str = "standard") -> dict:
    """Return a dict of {display_name: estimator} based on task and training mode."""
    if task_type == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        }
        if mode == "standard":
            models.update({
                "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=42),
                "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
                "KNN": KNeighborsClassifier(),
                "SVM": CalibratedClassifierCV(SVC(random_state=42), ensemble=False),
            })
        return models

    # Regression
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    if mode == "standard":
        models.update({
            "Ridge": Ridge(),
            "Extra Trees Regressor": ExtraTreesRegressor(n_estimators=100, random_state=42),
            "HistGradientBoosting Regressor": HistGradientBoostingRegressor(random_state=42),
        })
    return models