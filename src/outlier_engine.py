# src/outlier_engine.py

import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def detect_outliers_daily(
    df_daily: pd.DataFrame,
    date_col: str,
    target_col: str,
    reg_col: Optional[str] = None,
    rolling_window: int = 7,
) -> pd.DataFrame:
    """
    Detect outliers on a DAILY aggregated series.
    df_daily must already have one row per date.

    Methods:
    - IQR-based outliers on target
    - Rolling z-score outliers on target
    - Optional IQR on regressor
    - Optional residual-based outliers from simple regression: target ~ regressor

    Returns a copy with extra boolean columns:
      - outlier_target_iqr
      - outlier_target_rolling
      - outlier_reg_iqr (if reg_col)
      - outlier_resid (if reg_col)
      - outlier_any
    """
    df = df_daily.copy()
    df = df.sort_values(date_col).reset_index(drop=True)

    # --- IQR on target ---
    q1 = df[target_col].quantile(0.25)
    q3 = df[target_col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df["outlier_target_iqr"] = (df[target_col] < lower) | (df[target_col] > upper)

    # --- Rolling z-score on target ---
    roll_mean = df[target_col].rolling(rolling_window, center=True).mean()
    roll_std = df[target_col].rolling(rolling_window, center=True).std()
    z = (df[target_col] - roll_mean) / (roll_std.replace(0, np.nan))
    df["outlier_target_rolling"] = z.abs() > 3

    # --- Outliers on regressor (IQR) ---
    if reg_col is not None and reg_col in df.columns:
        q1_r = df[reg_col].quantile(0.25)
        q3_r = df[reg_col].quantile(0.75)
        iqr_r = q3_r - q1_r
        lower_r = q1_r - 1.5 * iqr_r
        upper_r = q3_r + 1.5 * iqr_r
        df["outlier_reg_iqr"] = (df[reg_col] < lower_r) | (df[reg_col] > upper_r)
    else:
        df["outlier_reg_iqr"] = False

    # --- Residual-based outliers: target ~ regressor ---
    if reg_col is not None and reg_col in df.columns:
        valid_mask = df[[target_col, reg_col]].notna().all(axis=1)
        df["outlier_resid"] = False
        if valid_mask.sum() >= 10:
            X = df.loc[valid_mask, [reg_col]].values
            y = df.loc[valid_mask, target_col].values
            model = LinearRegression()
            model.fit(X, y)
            y_pred = model.predict(X)
            resid = y - y_pred
            resid_std = resid.std()
            if resid_std > 0:
                resid_outlier = np.abs(resid) > 3 * resid_std
                df.loc[valid_mask, "outlier_resid"] = resid_outlier
    else:
        df["outlier_resid"] = False

    # --- Combine ---
    df["outlier_any"] = (
        df["outlier_target_iqr"]
        | df["outlier_target_rolling"]
        | df["outlier_reg_iqr"]
        | df["outlier_resid"]
    )

    return df


def clean_outliers_daily(
    df_outliers: pd.DataFrame,
    date_col: str,
    target_col: str,
    reg_col: Optional[str] = None,
    strategy: str = "winsorize",
    rolling_window: int = 7,
) -> pd.DataFrame:
    """
    Create a cleaned version of the daily series based on chosen strategy.

    Strategies:
    - "keep": no change
    - "winsorize": cap outlier rows at p95 (separately for target & regressor)
    - "remove": remove outlier rows entirely
    - "rolling_mean": replace outlier target with rolling mean (reg kept as-is)
    """
    df = df_outliers.copy().sort_values(date_col).reset_index(drop=True)

    if strategy == "keep":
        return df

    if "outlier_any" not in df.columns:
        raise ValueError("df_outliers must contain 'outlier_any' column. Run detect_outliers_daily first.")

    is_out = df["outlier_any"]

    if strategy == "remove":
        # Just drop rows with any outlier flag
        return df.loc[~is_out].reset_index(drop=True)

    if strategy == "winsorize":
        # Cap at p95 based on non-outlier rows
        non_out = df.loc[~is_out]
        if non_out.empty:
            return df  # nothing to base on

        p95_target = non_out[target_col].quantile(0.95)
        df.loc[is_out & df[target_col].notna(), target_col] = np.minimum(
            df.loc[is_out, target_col], p95_target
        )

        if reg_col is not None and reg_col in df.columns:
            p95_reg = non_out[reg_col].quantile(0.95)
            df.loc[is_out & df[reg_col].notna(), reg_col] = np.minimum(
                df.loc[is_out, reg_col], p95_reg
            )

        return df

    if strategy == "rolling_mean":
        # Replace outlier target with rolling mean; reg left as-is
        roll_mean = df[target_col].rolling(rolling_window, center=True).mean()
        df.loc[is_out & roll_mean.notna(), target_col] = roll_mean[is_out & roll_mean.notna()]
        return df

    raise ValueError(f"Unknown cleaning strategy '{strategy}'")


def evaluate_outlier_impact(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    target_col: str,
    reg_col: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compare a SIMPLE daily model's performance on raw vs cleaned data.
    Model: target ~ regressor (if reg_col provided) else naive lag-1 target.

    Returns:
      {
        "raw":   {"r2": ..., "rmse": ..., "mae": ...},
        "clean": {"r2": ..., "rmse": ..., "mae": ...}
      }
    """
    def _build_dataset(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        df = df.sort_values(df.columns[0]).reset_index(drop=True)
        if reg_col is not None and reg_col in df.columns:
            valid = df[[target_col, reg_col]].notna().all(axis=1)
            X = df.loc[valid, [reg_col]].values
            y = df.loc[valid, target_col].values
        else:
            # naive: use lag-1 target as feature
            df = df.copy()
            df["lag1"] = df[target_col].shift(1)
            valid = df[["lag1", target_col]].notna().all(axis=1)
            X = df.loc[valid, ["lag1"]].values
            y = df.loc[valid, target_col].values
        return X, y

    # Raw
    X_raw, y_raw = _build_dataset(df_raw)
    metrics_raw = {"r2": np.nan, "rmse": np.nan, "mae": np.nan}
    if len(y_raw) >= 10:
        m_raw = LinearRegression()
        m_raw.fit(X_raw, y_raw)
        y_hat_raw = m_raw.predict(X_raw)
        metrics_raw = {
            "r2": float(r2_score(y_raw, y_hat_raw)),
            "rmse": float(np.sqrt(mean_squared_error(y_raw, y_hat_raw))),
            "mae": float(mean_absolute_error(y_raw, y_hat_raw)),
        }

    # Clean
    X_clean, y_clean = _build_dataset(df_clean)
    metrics_clean = {"r2": np.nan, "rmse": np.nan, "mae": np.nan}
    if len(y_clean) >= 10:
        m_clean = LinearRegression()
        m_clean.fit(X_clean, y_clean)
        y_hat_clean = m_clean.predict(X_clean)
        metrics_clean = {
            "r2": float(r2_score(y_clean, y_hat_clean)),
            "rmse": float(np.sqrt(mean_squared_error(y_clean, y_hat_clean))),
            "mae": float(mean_absolute_error(y_clean, y_hat_clean)),
        }

    return {"raw": metrics_raw, "clean": metrics_clean}
