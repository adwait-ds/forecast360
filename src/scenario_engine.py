from typing import Dict, Iterable, Optional

import pandas as pd

from .modeler import PanelRegressorMulti


def apply_dim_regressor_overrides(
    future_panel: pd.DataFrame,
    dim_col: str,
    reg_col: str,
    overrides: Dict[str, float]
) -> pd.DataFrame:
    """
    overrides = {dim_value: new_regressor_per_day}
    Example: {"Google": 100000, "Meta": 80000}
    Changes reg_col for those dimension values across the whole horizon.
    """
    df = future_panel.copy()
    dim_str = df[dim_col].astype(str)
    for dim_val, new_reg in overrides.items():
        mask = dim_str == str(dim_val)
        df.loc[mask, reg_col] = float(new_reg)
    return df


def solve_for_target_sum_global_multiplier(
    model: PanelRegressorMulti,
    base_future_panel: pd.DataFrame,
    date_col: str,
    dim_col: str,
    reg_col: str,
    target_col: str,
    target_sum: float,
    dims_to_adjust: Optional[Iterable[str]] = None,
    low_mult: float = 0.1,
    high_mult: float = 5.0,
    tol: float = 1e-2,
    max_iter: int = 25
):
    """
    Binary search a single global multiplier on reg_col (optionally only for dims_to_adjust)
    so that total predicted target over horizon is close to target_sum.

    Returns:
      best_mult, best_preds (panel df with predicted target)
    """
    if dims_to_adjust is not None:
        dims_to_adjust = set(str(d) for d in dims_to_adjust)

    def forecast_total(mult: float):
        df = base_future_panel.copy()
        if dims_to_adjust is None:
            df[reg_col] = df[reg_col] * mult
        else:
            mask = df[dim_col].astype(str).isin(dims_to_adjust)
            df.loc[mask, reg_col] = df.loc[mask, reg_col] * mult

        preds = model.predict_for_panel(df)
        total = preds[target_col].sum()
        return total, preds

    lo, hi = low_mult, high_mult
    best_mult = 1.0
    best_preds = None

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        total_mid, preds_mid = forecast_total(mid)
        best_mult = mid
        best_preds = preds_mid

        if abs(total_mid - target_sum) <= tol * max(target_sum, 1.0):
            break

        if total_mid < target_sum:
            lo = mid
        else:
            hi = mid

    return best_mult, best_preds
