"""Code that trains models."""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from pathlib import Path
from sklearn.model_selection import RandomizedSearchCV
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

# Search space per model (same random search, same budget for all four)
PARAM_GRIDS = {
    "logreg": {"classifier__C": [0.01, 0.1, 1, 10, 100]},
    "random_forest": {
        "classifier__n_estimators": [100, 300],
        "classifier__max_depth": [None, 5, 10],
        "classifier__min_samples_leaf": [1, 5, 10],
    },
    "gradient_boosting": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [2, 3],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__subsample": [0.7, 1.0],
    },
    "xgboost": {
        "classifier__max_depth": [3, 5, 7],
        "classifier__learning_rate": [0.01, 0.1, 0.3],
        "classifier__n_estimators": [100, 200],
        "classifier__reg_alpha": [0, 0.1, 1],
        "classifier__reg_lambda": [0, 0.1, 1],
    },
}

def tune_models(models, preprocessor, X, y, n_iter=20, cv=5):
    """Tune each model with the same random search (scored by PR-AUC); return a results table."""
    rows, best = [], {}
    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        search = RandomizedSearchCV(pipe, PARAM_GRIDS[name], n_iter=n_iter,
                                    scoring="average_precision", cv=cv,
                                    random_state=42, n_jobs=-1)
        search.fit(X, y)
        best[name] = search.best_estimator_
        rows.append({"model": name, "pr_auc_cv": round(search.best_score_, 4),
                     "best_params": search.best_params_})
    return pd.DataFrame(rows).sort_values("pr_auc_cv", ascending=False), best