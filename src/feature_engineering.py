import pandas as pd
from typing import List, Tuple


def add_time_features(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df[date_col].dt.dayofweek
    df["week_of_year"] = df[date_col].dt.isocalendar().week.astype(int)
    df["month"] = df[date_col].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags=(1, 7)
) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    df[f"{target_col}_roll_7"] = df[target_col].rolling(window=7, min_periods=1).mean()
    return df


def build_feature_frame(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    regressor_cols: List[str],
    lags=(1, 7)
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Adds time + lag features and returns (df_with_features, feature_cols)
    """
    df = df.copy()
    df = df.sort_values(date_col)
    df = add_time_features(df, date_col)
    df = add_lag_features(df, target_col, lags=lags)

    lag_cols = [f"{target_col}_lag_{lag}" for lag in lags] + [f"{target_col}_roll_7"]

    feature_cols = regressor_cols + [
        "day_of_week",
        "week_of_year",
        "month",
        "is_weekend",
    ] + lag_cols

    # ensure we have only those feature columns that actually exist
    feature_cols = [c for c in feature_cols if c in df.columns]

    return df, feature_cols


def train_dataset(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    drop_na: bool = True
):
    train_df = df.copy()
    if drop_na:
        train_df = train_df.dropna(subset=feature_cols + [target_col])
    X = train_df[feature_cols]
    y = train_df[target_col]
    return X, y
