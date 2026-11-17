"""Load a saved model and predict on new rows."""


def load_model(path):
    """Load a .joblib model from models/."""
    raise NotImplementedError


def predict(model, df):
    """Return predictions for a DataFrame with the training columns."""
    raise NotImplementedError
