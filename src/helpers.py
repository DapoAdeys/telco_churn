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


def placeholder_report(df, values=("?", "", "na", "n/a", "null", "none", "-", "unknown")):
    """Per column: NaN, text stand-ins, % of text that parses as a number, unique count; check = suspect."""
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        text = not pd.api.types.is_numeric_dtype(s)
        t = s.astype(str).str.strip()
        stand = int(t.str.lower().isin(values).sum()) if text else 0
        share = pd.to_numeric(t, errors="coerce").notna().mean() if text and len(t) else 1.0
        nan = int(df[c].isna().sum())
        rows.append({
            "column": c,
            "dtype": str(df[c].dtype),
            "nan": nan,
            "stand_ins": stand,
            "pct_numeric": round(share * 100, 1),
            "unique": int(df[c].nunique()),
            "check": bool(nan or stand or 0 < share < 1),
        })
    return pd.DataFrame(rows).set_index("column").sort_values("check", ascending=False, kind="stable")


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
