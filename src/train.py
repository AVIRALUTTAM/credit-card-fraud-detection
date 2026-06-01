from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False


def build_models(random_state: int = 42, scale_pos_weight: float = 1.0) -> dict:
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, solver="liblinear", class_weight="balanced", random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced",
            random_state=random_state,
        ),
    }
    if _HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="aucpr",
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )
    return models


def fit_models(models: dict, X_train, y_train) -> dict:
    fitted = {}
    for name, model in models.items():
        print(f"  → training {name} ...")
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted
