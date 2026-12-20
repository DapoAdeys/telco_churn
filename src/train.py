"""Code that trains models."""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from pathlib import Path
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def build_candidate_models(y_train):
    """Return the same 4 models, before and after class weighting."""
    # Class ratio for XGBoost (non-churners / churners)
    ratio = (y_train == 0).sum() / (y_train == 1).sum()

    return {
        "before": {
            "logreg": LogisticRegression(max_iter=1000),
            "random_forest": RandomForestClassifier(random_state=42),
            "gradient_boosting": GradientBoostingClassifier(random_state=42),
            "xgboost": XGBClassifier(random_state=42),
        },
        "after": {
            "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "random_forest": RandomForestClassifier(random_state=42, class_weight="balanced"),
            "gradient_boosting": GradientBoostingClassifier(random_state=42),  # no class_weight option
            "xgboost": XGBClassifier(random_state=42, scale_pos_weight=ratio),
        },
    }

def cross_validate_models(models, preprocessor, X_train, y_train, cv=5):
    """Score each model with cross-validation (churn class only)."""
    results = {}
    for stage, stage_models in models.items():
        for name, clf in stage_models.items():
            pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
            y_train_pred = cross_val_predict(pipe, X_train, y_train, cv=cv, n_jobs=-1)
            results[(stage, name)] = classification_report(y_train, y_train_pred, output_dict=True)["1"]
    return results
