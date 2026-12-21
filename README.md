# Telco Customer Churn Prediction

Predict which telecom customers will leave, so the company can offer them a retention deal before they go.

## Goal
Catch as many churners as possible. A missed churner costs a customer, while a false alarm only costs a retention offer. The main metric is **recall on the churn class**, with precision tracked so false alarms stay reasonable. Models are compared on PR-AUC (how well they rank customers by risk).

## Data
- 7,043 customers (5,634 train / 1,409 test), 20 columns after removing the customer ID.
- About 26% of customers churn (imbalanced target).

## Approach
1. **Setup, EDA and cleaning:** hidden placeholders in `TotalCharges`, type fixes, train/test split.
2. **Baseline:** logistic regression, random forest, gradient boosting and XGBoost, compared with 5-fold cross-validation (CV).
3. **Fine-tuning:** class weights, feature experiments, hyperparameter tuning for all four models, repeated-CV comparison.
4. **Final model:** gradient boosting, threshold chosen on CV, evaluated once on the test set.

## What we tried (PR-AUC, CV on train)
| Experiment | PR-AUC | Verdict |
|---|---|---|
| Reference (19 columns, logistic regression) | 0.659 | baseline |
| Class weights (all models) | unchanged | recall up, precision down: same effect as lowering the threshold |
| H1: drop gender, PhoneService, MultipleLines | 0.646 | rejected |
| H2: service counts | 0.656 | no gain |
| H3: new + month-to-month flag | 0.662 | within noise |
| PCA (95% variance) | 0.654 | no gain, rejected |
| Tuned gradient boosting | 0.672 | highest of the four |
| Tuned random forest / XGBoost | 0.668 / 0.665 | about +0.05 vs defaults |
| Tuned logistic regression | 0.662 | tuning kept the default settings (C=1) |

## Model choice: gradient boosting
- After tuning, all four models score within 0.01 PR-AUC. Gradient boosting was at or near the top in every comparison.
- Its edge over logistic regression is small (about +0.7 points of churners found) and not statistically proven. We chose it because, with a large customer base, a small consistent edge is worth money. Logistic regression is the simple fallback.
- The model is unweighted and the decision threshold is set explicitly: **0.30**, chosen on training CV (about 75% recall with precision near 50%) and confirmed on the test set.

## Results (test set: 1,409 customers, 374 churners)
- **PR-AUC 0.66, ROC-AUC 0.85** (random: 0.27 and 0.50), in line with the CV scores, so no sign of overfitting.
- **Threshold 0.30:** catches 278 of 374 churners (recall 0.74), precision 0.53, 244 false alarms. It was chosen on training data (CV); in practice the best value depends on contact cost versus the value of a saved customer.
- **Targeting:** the riskiest 10% of customers (141) hold 29% of all churners, with a 77% churn rate (2.9× the average). The riskiest 20% hold 51%.
- **Caveats:** with 374 churners, test figures carry about ±4 to 5 points of uncertainty. Scores rank customers by risk; they are not calibrated probabilities.
- Notebook 03 has the interactive gain curve and a scored customer list.
<img src="reports/figures/gain_curve.png" width="550" alt="Gain curve">

## What drives churn
![SHAP summary](reports/figures/shap_summary.png)

## Business value (illustrative simulation)
Assumptions: a $1,000 budget at $5 per contact (200 customers), and a 3-month horizon.
- Calling the 200 riskiest customers reaches **145 churners**, versus about 53 for 200 random customers: 2.7× more.
- The revenue those churners would take away over 3 months: **$33,842** versus $11,589 at random.
- "Reached" is not "saved": the figures show the opportunity, and the budget, call cost and horizon are assumptions.

<img src="reports/figures/budget_gain.png" width="600" alt="Budget simulation: model vs random">

## Repository structure

- `notebooks/`: 01 EDA and cleaning, 02 baseline, 03 fine-tuning and evaluation
- `src/`: reusable code (`data_prep`, `features`, `train`, `metrics`, `infer`)
- `models/`: saved final pipeline (`churn_pipeline.joblib`)
- `reports/figures/`: plots
- `pyproject.toml`: install with `pip install -e .`

## Status
| Step | Status |
|---|---|
| 01 Setup, EDA and cleaning | Done |
| 02 Baseline model | Done |
| 03 Fine-tuning and evaluation | Done |