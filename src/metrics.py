"""Evaluation metrics shared by the baseline and finetuned notebooks."""
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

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


def threshold_sweep(y_true, y_proba, thresholds):
    """Return churn recall, precision and F1 at each threshold."""
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        rows.append({
            "threshold": t,
            "recall": recall_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "f1-score": f1_score(y_true, y_pred),
        })
    return pd.DataFrame(rows).set_index("threshold")
