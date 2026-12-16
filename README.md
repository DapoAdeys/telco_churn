# Telco Customer Churn Prediction

Predict which telecom customers will leave, so the company can offer them a retention deal before they go.

## Goal
Catch as many churners as possible. A missed churner costs a customer, while a false alarm only costs a retention offer. The main metric is **recall on the churn class**, with precision tracked so false alarms stay reasonable.

## Data
- 7,043 customers (5,634 train / 1,409 test), 20 columns after removing the customer ID.
- About 26% of customers churn (imbalanced target).

## Approach
1. **Setup, EDA and cleaning:** hidden placeholders in `TotalCharges`, type fixes, train/test split.
2. **Baseline:** logistic regression, random forest, gradient boosting and XGBoost, compared with 5-fold cross-validation.
3. **Fine-tuning:** class weighting, threshold analysis, final model saved as a pipeline.

## Results so far (cross-validation on the training set)
| Model | Recall (before to after class weights) | Precision (before to after) |
|---|---|---|
| Logistic regression | 0.55 to 0.80 | 0.66 to 0.52 |
| XGBoost | 0.52 to 0.65 | 0.60 to 0.54 |
| Random forest | 0.49 to 0.64 | 0.64 to 0.57 |

Class weights trade precision for recall. Final test-set results will be added after the last step.

## Repository structure
- `notebooks/`: 01 EDA and cleaning, 02 baseline, 03 fine-tuning
- `src/`: reusable code (`data_prep`, `features`, `train`, `metrics`, `infer`)
- `pyproject.toml`: install with `pip install -e .`

## Status
| Step | Status |
|---|---|
| 01 Setup, EDA and cleaning | Done |
| 02 Baseline model | Done |
| 03 Finetuned model | In progress |