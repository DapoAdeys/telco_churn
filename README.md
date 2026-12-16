# telco_churn

What this project is about (one or two sentences).
# Telco Customer Churn: Scoring Model

A scoring model that estimates the **probability that a telecom customer will leave** (churn), so that retention efforts can focus on the customers most at risk.

## Data

- **Source:** Telco Customer Churn dataset (IBM sample data, published on Kaggle as `blastchar/telco-customer-churn`).
- **Size:** 7,043 customers, 21 columns (customer profile, services subscribed, contract and billing information).
- **Target:** `Churn` (Yes/No).
- The raw data file is **not included** in this repository. Download it from Kaggle and place it in `data/raw/`.
- A data dictionary is in `reports/`. Column descriptions come from third-party documentation of the dataset and are not an official IBM dictionary.

## Approach

1. **Split first.** The data is split 80/20 (stratified on `Churn`, `random_state=42`) before any exploration, so the test set stays untouched until the final evaluation.
2. **Explore and clean on the training set.** Hidden missing values are detected with a custom helper (`src/helpers.py`), because `isna()` alone does not see blank text.
3. **Baseline model:** a scikit-learn pipeline (scaling and one-hot encoding, then logistic regression).
4. **Tuned model:** cross-validation and a grid search on the regularization strength.
5. **Report:** comparison of both models and their limits in `reports/model_report.md`.

### Key data decisions

- `customerID` is dropped: a unique label with no predictive value.
- `TotalCharges` is stored as text because of blank values. All blank rows are new customers (`tenure == 0`) who have not been billed yet, so they are set to 0. This was checked in both directions: every blank is a new customer, and every new customer is blank.

## Project structure

```
data/raw/          original data, never edited by hand (not tracked)
data/processed/    cleaned train and test sets (not tracked)
notebooks/         01 setup, EDA and cleaning; 02 baseline model; 03 finetuned model
src/               reusable code: helpers, data preparation, training, inference, metrics
models/            saved models
reports/           data dictionary and model report
```

## How to run

1. Download the dataset from Kaggle (`blastchar/telco-customer-churn`) and save it as `data/raw/telco_customer_churn.csv`.
2. Create the environment and install the packages.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Open the notebooks in VS Code or Jupyter and run each one top to bottom, in order: 01, 02, 03. Notebook 01 saves the cleaned files in `data/processed/`, which 02 and 03 need.

Tested with Python TODO (run `python --version`).

## Status

| Step | Status |
|---|---|
| 01 Setup, EDA and cleaning | Done |
| 02 Baseline model | In progress |
| 03 Finetuned model | To do |

## Results

To be added once the models are evaluated.

## Author

Dapo

## Structure
- data/raw: original data, never edited by hand
- data/processed: cleaned data created from raw
- notebooks: Jupyter notebooks
- src: reusable code imported by the notebooks
- reports/figures: saved charts
