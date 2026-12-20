"""Evaluation metrics shared by the baseline and finetuned notebooks."""

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

def report(y_true, y_pred):
    """Return the metrics chosen for this problem."""
    raise NotImplementedError

def results_table(results):
    """Return one row of churn scores per stage and model."""
    return pd.DataFrame(results).T[["recall", "precision", "f1-score"]]

def compare_before_after(results):
    """Compare before vs after, sorted by recall."""
    scores = results_table(results)
    before, after = scores.loc["before"], scores.loc["after"]

    comparison = pd.concat({"before": before, "after": after, "change": after - before}, axis=1)
    comparison = comparison.swaplevel(axis=1)[["recall", "precision", "f1-score"]]
    return comparison.sort_values(("recall", "after"), ascending=False)

def lift_table(y_true, proba, n_groups=10):
    """Rank customers by risk, split into groups; return churn rate, lift and cumulative gain."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": proba})
    d = d.sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = pd.qcut(d.index, n_groups, labels=range(1, n_groups + 1))
    tbl = d.groupby("decile", observed=True).agg(customers=("y", "size"), churners=("y", "sum"))
    tbl["churn_rate"] = tbl.churners / tbl.customers
    tbl["lift"] = tbl.churn_rate / d.y.mean()
    tbl["cum_gain"] = tbl.churners.cumsum() / d.y.sum()
    return tbl

def plot_gain_curve(tbl, save_path=None):
    """Plot % of churners found vs % of customers contacted; optionally save the PNG."""
    n = len(tbl)
    x = [0] + [100 * i / n for i in range(1, n + 1)]
    y = [0] + [100 * v for v in tbl.cum_gain]
    plt.plot(x, y, marker="o", label="model")
    plt.plot([0, 100], [0, 100], "--", label="random")
    plt.xlabel("% of customers contacted (highest risk first)")
    plt.ylabel("% of churners captured")
    plt.legend()
    plt.grid(alpha=0.3)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

def ranking_scores(models, preprocessor, X, y, cv=5):
    """Cross-validated PR-AUC and ROC-AUC per model, unweighted (before) vs class-weighted (after)."""
    rows = []
    for version in ["before", "after"]:
        for name, clf in models[version].items():
            pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
            proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
            rows.append({"model": name, "version": version,
                         "pr_auc": average_precision_score(y, proba),
                         "roc_auc": roc_auc_score(y, proba)})
    table = pd.DataFrame(rows).pivot(index="model", columns="version", values=["pr_auc", "roc_auc"])
    return table.sort_index(axis=1, ascending=[True, False]).round(3)

def churners_found(estimator, X, y):
    """Share of all churners found when flagging as many customers as there are churners."""
    proba = pd.Series(estimator.predict_proba(X)[:, 1], index=y.index)
    n_flagged = int(y.mean() * len(y))          # as many customers as there are churners
    flagged = proba.nlargest(n_flagged).index   # the riskiest ones
    return y.loc[flagged].sum() / y.sum()