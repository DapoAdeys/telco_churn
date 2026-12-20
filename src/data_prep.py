"""Data preparation: raw file to a clean table, ready for the pipeline."""
import pandas as pd

def load_raw(path):
    """Read the raw CSV from data/raw."""
    return pd.read_csv(path)

def clean(df):
    """Apply the cleaning decisions from the EDA notebook and return a new DataFrame."""
    df = df.drop(columns=["customerID"], errors="ignore")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0.0
    return df

def load_data(data_dir="../data/processed"):
    """Load the saved 80/20 split and return train and test."""
    train_df = pd.read_parquet(f"{data_dir}/train_clean.parquet")
    test_df = pd.read_parquet(f"{data_dir}/test_clean.parquet")
    return train_df, test_df

def make_xy(df):
    """Separate the features from the target, encoded as Yes=1, No=0."""
    X = df.drop(columns="Churn")
    y = (df["Churn"] == "Yes").astype(int)
    return X, y
