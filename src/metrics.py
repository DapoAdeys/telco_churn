"""Evaluation metrics shared by the baseline and finetuned notebooks."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.metrics import (average_precision_score, roc_auc_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)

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
    """Interactive gain curve: hover to see % of customers contacted and churners found."""
    x = [0] + list(tbl["customers"].cumsum() / tbl["customers"].sum() * 100)
    y = [0] + list(tbl["cum_gain"] * 100)
    found = [0] + list(tbl["churners"].cumsum())
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="lines+markers", name="model", customdata=found,
                    hovertemplate="Contacted: %{x:.0f}%<br>Churners found: %{y:.1f}% (%{customdata})")
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", name="random", line=dict(dash="dash"), hoverinfo="skip")
    fig.update_layout(title="Gain curve", xaxis_title="% of customers contacted (riskiest first)",
                      yaxis_title="% of churners found", width=600, height=400)
    if save_path:
        fig.write_image(save_path)
    return fig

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

def threshold_table(y_true, proba, thresholds):
    """Recall, precision, F1, missed churners (FN) and false alarms (FP) at each threshold."""
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        rows.append({"threshold": t, "recall": recall_score(y_true, pred),
                     "precision": precision_score(y_true, pred), "f1": f1_score(y_true, pred),
                     "missed churners (FN)": fn, "false alarms (FP)": fp})
    return pd.DataFrame(rows).set_index("threshold").round(3)