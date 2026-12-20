"""Load a saved model and predict on new rows."""

import joblib

def load_model(path):
    """Load a .joblib model from models/."""
    return joblib.load(path)


def predict(model, df):
    """Return churn probabilities (0 to 1) for a DataFrame with the training columns."""
    return model.predict_proba(df)[:, 1]
