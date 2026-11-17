"""Data-quality checks that work on any DataFrame.

missing_report      missing values per column
placeholder_report  text stand-ins for missing data, per column
outlier_report      outliers per numeric column (IQR rule)
"""
import pandas as pd


def missing_report(df):
    """Missing values per column, worst first."""
    out = pd.DataFrame({
        "missing": df.isna().sum(),
        "percent": (df.isna().mean() * 100).round(1),
    })
    return out.sort_values("missing", ascending=False)


def placeholder_report(df, values=("?", "", "na", "n/a", "null", "none", "-")):
    """Text stand-ins for missing data (?, NA, -), counted per column."""
    text = df.select_dtypes(include=["object", "string"])
    found = {c: int(text[c].dropna().astype(str).str.strip().str.lower().isin(values).sum()) for c in text}
    out = pd.Series(found, name="placeholders", dtype="int64")
    return out[out > 0].sort_values(ascending=False).to_frame()


def outlier_report(df, k=1.5):
    """Outliers per numeric column by the IQR rule: count, percent and fences."""
    num = df.select_dtypes(include="number")
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - k * iqr, q3 + k * iqr
    mask = (num < low) | (num > high)
    out = pd.DataFrame({
        "outliers": mask.sum(),
        "percent": (mask.mean() * 100).round(1),
        "low": low.round(2),
        "high": high.round(2),
    })
    return out.sort_values("outliers", ascending=False)
