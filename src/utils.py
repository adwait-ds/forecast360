import pandas as pd


def safe_numeric_cols(df: pd.DataFrame):
    return df.select_dtypes(include=["number"]).columns.tolist()


def safe_categorical_cols(df: pd.DataFrame, exclude=None):
    if exclude is None:
        exclude = []
    return [
        c for c in df.columns
        if c not in exclude and df[c].dtype == "object"
    ]
