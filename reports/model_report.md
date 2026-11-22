# Model report: telco_churn

## Problem
- What is predicted, and why it matters: Whether a telecom customer will leave (churn). If the company can flag likely churners early, it can target them with a retention offer. Keeping a customer costs less than replacing one.
- Target and metric (and why this metric): Target is `Churn` (yes/no). Primary metric is F1 on the churn class, with recall and precision reported alongside it. Churners are a minority, so accuracy is misleading: a dummy that predicts "nobody churns" scores high accuracy while catching zero churners. Recall matters because a missed churner is lost revenue. Precision matters because flagging everyone wastes the retention budget. TODO: confirm once the cost of a retention offer vs a lost customer is known.

## Data
- Source, size, target balance: Source: TODO (confirm the exact Kaggle dataset name). Size: TODO rows x columns (`df.shape`). Target balance: TODO (`df["Churn"].value_counts(normalize=True)`). Split: 80/20, stratified on `Churn`, `random_state=42`, done before any exploration so the test set stays untouched until final evaluation.
- Cleaning decisions (from notebook 01):
  - Dropped `customerID`: a unique label with no predictive value.
  - `TotalCharges` was stored as text because of 10 blank entries (invisible to `isna()`, found with the `placeholder_report` helper).
  - All 10 blanks are customers with `tenure == 0` (new, not yet billed), checked in both directions. They were set to 0 rather than filled with the median, because the true value is "nothing billed yet".
  - `Churn` is kept in the saved files and separated into `y` at the start of notebook 02, to avoid target leakage.

## Baseline (notebook 02)
- Model and pipeline:
- Score:

## Finetuned model (notebook 03)
- What was tuned, and how:
- Score:

## Comparison
- Did tuning beat the baseline, by how much, and is it worth the extra complexity?

## Limits and next steps
-
