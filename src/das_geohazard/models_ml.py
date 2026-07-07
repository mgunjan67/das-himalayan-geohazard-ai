"""Classical machine-learning model factories."""

from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def classifier_factories(random_seed: int = 42) -> dict[str, object]:
    models: dict[str, object] = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=200, random_state=random_seed, class_weight="balanced_subsample"),
        "GradientBoostingClassifier": GradientBoostingClassifier(random_state=random_seed),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(random_state=random_seed),
        "SVM": Pipeline([("scale", StandardScaler()), ("svc", SVC(probability=True, class_weight="balanced"))]),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(random_state=random_seed, eval_metric="mlogloss")
    except Exception:
        pass
    return models
