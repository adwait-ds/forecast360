# import pandas as pd
# from typing import Tuple, List


# def load_csv(uploaded_file) -> pd.DataFrame:
#     return pd.read_csv(uploaded_file)


# def infer_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
#     """
#     Returns: (date_candidates, numeric_cols, categorical_cols)
#     """
#     numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

#     # guess date columns
#     date_candidates = []
#     for col in df.columns:
#         if "date" in col.lower():
#             date_candidates.append(col)
#         else:
#             try:
#                 parsed = pd.to_datetime(df[col], errors="coerce")
#                 if parsed.notna().mean() > 0.8:
#                     date_candidates.append(col)
#             except Exception:
#                 continue
#     date_candidates = list(dict.fromkeys(date_candidates))

#     categorical_cols = [
#         c for c in df.columns
#         if c not in numeric_cols and c not in date_candidates
#     ]

#     return date_candidates, numeric_cols, categorical_cols


# def parse_dates(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
#     df = df.copy()
#     df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
#     df = df.dropna(subset=[date_col])
#     df = df.sort_values(date_col)
#     return df


# def aggregate_daily_total(
#     df: pd.DataFrame,
#     date_col ,
#     target_col: str
# ) -> pd.DataFrame:
#     """
#     Total-level daily series for EDA and top-line forecast view.
#     """
#     return (
#         df[[date_col, target_col]]
#         .groupby(date_col, as_index=False)
#         .sum(numeric_only=True)
#     )


# def aggregate_daily_panel(
#     df: pd.DataFrame,
#     date_col,
#     dim_cols: list,
#     target_col: str,
#     reg_col: str
# ) -> pd.DataFrame:
#     """
#     Panel data at [date, dim1, dim2, ...] level.
#     """
#     cols = [date_col] + dim_cols + [target_col, reg_col]
#     return (
#         df[cols]
#         .groupby([date_col] + dim_cols, as_index=False)
#         .sum(numeric_only=True)
#     )

import pandas as pd
from typing import Tuple, List


def load_csv(uploaded_file) -> pd.DataFrame:
    """
    Basic CSV loader. We keep everything as-is and let parse_dates()
    handle the date conversion explicitly.
    """
    return pd.read_csv(uploaded_file)


def infer_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    """
    Returns:
        (date_candidates, numeric_cols, categorical_cols)

    - numeric_cols: all numeric dtypes
    - date_candidates: columns whose name looks like a date column OR
      can be parsed as datetime for >80% of rows
    - categorical_cols: everything else
    """
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    # guess date columns
    date_candidates: List[str] = []
    for col in df.columns:
        if "date" in col.lower():
            date_candidates.append(col)
        else:
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() > 0.8:
                    date_candidates.append(col)
            except Exception:
                continue

    # de-duplicate while preserving order
    date_candidates = list(dict.fromkeys(date_candidates))

    categorical_cols = [
        c for c in df.columns
        if c not in numeric_cols and c not in date_candidates
    ]

    return date_candidates, numeric_cols, categorical_cols


# def parse_dates(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
#     """
#     Ensure the chosen date column is a proper pandas datetime64[ns].

#     - Coerces invalid dates to NaT and drops those rows
#     - Normalizes to date (removes time component) to make daily grouping stable
#     - Sorts by date
#     """
#     df = df.copy()
#     # Convert to datetime; invalid -> NaT
#     df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

#     # Drop rows where date failed to parse
#     df = df.dropna(subset=[date_col])

#     # Normalize to midnight so that, e.g., 2024-01-01 10:00 and 2024-01-01 15:00
#     # become the same "daily" bucket
#     df[date_col] = df[date_col].dt.normalize()

#     # Sort by date
#     df = df.sort_values(date_col).reset_index(drop=True)
#     return df


def parse_dates(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """
    Robust date parsing that auto-detects if the column is in DD-MM-YYYY
    or MM-DD-YYYY and picks the interpretation that:
      1) Has the most valid rows
      2) Has dates in a realistic year range (1980–2100)
      3) Has the highest number of unique dates (avoids collapsing many days)

    Then:
      - Drops invalid dates
      - Normalizes time to midnight
      - Sorts by date
    """
    df = df.copy()
    s = df[date_col]

    # Try normal parse (month-first / ISO)
    parsed1 = pd.to_datetime(s, errors="coerce", infer_datetime_format=True)

    # Try day-first parse (e.g. 01-03-2025 = 1st March)
    parsed2 = pd.to_datetime(s, errors="coerce", dayfirst=True, infer_datetime_format=True)

    def score(parsed: pd.Series):
        """Return (quality_score, n_unique_dates) for this parse."""
        valid_ratio = parsed.notna().mean()
        if valid_ratio == 0:
            return (0.0, 0)

        years = parsed.dropna().dt.year
        in_range = ((years >= 1980) & (years <= 2100)).mean()
        uniq = parsed.dropna().nunique()

        # Quality: require both valid and in-range
        return (valid_ratio * in_range, uniq)

    score1 = score(parsed1)
    score2 = score(parsed2)

    # Pick the better parse: higher quality, then more unique dates
    if score2 > score1:
        parsed = parsed2
    else:
        parsed = parsed1

    # Apply chosen parse
    df[date_col] = parsed

    # Drop invalid
    df = df.dropna(subset=[date_col])

    # Normalize and enforce datetime64[ns]
    df[date_col] = df[date_col].dt.normalize().astype("datetime64[ns]")

    # Sort
    df = df.sort_values(date_col).reset_index(drop=True)
    return df

def aggregate_daily_total(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
) -> pd.DataFrame:
    """
    Aggregate to daily total for a single target column.

    Assumes date_col is already datetime (parse_dates should be called before).
    """
    # Work on a copy to avoid modifying input
    use_cols = [date_col, target_col]
    df_use = df[use_cols].copy()
    df_use[date_col] = pd.to_datetime(df_use[date_col])

    daily = (
        df_use
        .groupby(date_col, as_index=False)
        .sum(numeric_only=True)
        .sort_values(date_col)
        .reset_index(drop=True)
    )
    return daily


def aggregate_daily_panel(
    df: pd.DataFrame,
    date_col: str,
    dim_cols: List[str],
    target_col: str,
    reg_col: str,
) -> pd.DataFrame:
    """
    Panel data at [date, dim1, dim2, ...] level.

    Returns a DataFrame with columns:
        [date_col] + dim_cols + [target_col, reg_col]

    Assumes:
    - date_col is already datetime (parse_dates used earlier)
    - dim_cols exist in df (may be empty list)
    - target_col and reg_col are numeric
    """
    cols = [date_col] + dim_cols + [target_col, reg_col]
    df_use = df[cols].copy()

    # Ensure date is datetime just in case
    df_use[date_col] = pd.to_datetime(df_use[date_col])

    grouped = (
        df_use
        .groupby([date_col] + dim_cols, as_index=False)
        .sum(numeric_only=True)
        .sort_values([date_col] + dim_cols)
        .reset_index(drop=True)
    )
    return grouped
