"""Data preparation: raw file to a clean table, ready for the pipeline."""


def load_raw(path):
    """Read the raw CSV from data/raw."""
    raise NotImplementedError


def clean(df):
    """Apply the cleaning decisions from the EDA notebook and return a new DataFrame."""
    raise NotImplementedError
