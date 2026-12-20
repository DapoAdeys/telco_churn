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

## Experiments log (PR-AUC, 5-fold CV on train)
| Experiment | PR-AUC | Verdict |
|---|---|---|
| Reference (19 columns, logreg) | 0.6589 | baseline |
| H1: drop gender, PhoneService, MultipleLines | 0.6463 | hurt, rejected |
| H2: service counts | 0.6563 | no gain |
| H3: new + month-to-month flag | 0.6617 | within noise |
| PCA (95% variance) | 0.6536 | no gain, rejected |
| Tuned logreg (C=1, the default) | 0.6617 | default is already best |
| Tuned gradient boosting | 0.6714 | within noise, not adopted |

## Results so far (cross-validation on the training set)
| Model | Recall (before to after class weights) | Precision (before to after) |
|---|---|---|
| Logistic regression | 0.55 to 0.80 | 0.66 to 0.52 |
| XGBoost | 0.52 to 0.65 | 0.60 to 0.54 |
| Random forest | 0.49 to 0.64 | 0.64 to 0.57 |

Class weights trade precision for recall. Final test-set results will be added after the last step.
## Model choice: logistic regression
Logistic regression is the final model, for these reasons:
- **Ranking quality matches the best model.** In repeated cross-validation (15 splits), PR-AUC was 0.661 for logistic regression and 0.668 for gradient boosting, a tie within noise. XGBoost (0.627) and random forest (0.612) were consistently lower.
- **Extra effort gave no gain.** Class weights, dropping or grouping columns, PCA and hyperparameter tuning did not improve results in a meaningful way.
- **It is simple and explainable.** The coefficients show which features push a customer toward churn, and the model is fast to train and easy to maintain.
- **Class imbalance is handled at decision time.** The cut-off (or the share of customers to contact) is a business choice, not baked into the model.

### Test-set results (final check, threshold 0.5)
PR-AUC: __ | ROC-AUC: __ | Churn recall: __ | Churn precision: __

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