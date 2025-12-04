from typing import Optional, List
from datetime import timedelta

import pandas as pd
from typing import Optional, List
from datetime import timedelta

# Try LightGBM first, fall back to RandomForest if not available
try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None


class PanelRegressorMulti:
    """
    Panel model with:
    - multiple dimension columns (e.g. ['source', 'platform'])
    - one driver/regressor column (e.g. 'spend')
    - one target (e.g. 'account_open')

    Features:
    - time features (day_of_week, month)
    - one regressor
    - random forest / LightGBM on pooled panel
    """

    def __init__(
        self,
        date_col: str,
        dim_cols: List[str],
        target_col: str,
        reg_col: str,
        random_state: int = 42,
    ):
        self.date_col = date_col
        self.dim_cols = dim_cols
        self.target_col = target_col
        self.reg_col = reg_col

        # Main model: LightGBM, fallback: RandomForest
        self.model = LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=-1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
            )
        self.feature_cols: List[str] = []
        self.dim_keys: List[str] = []
        self.last_date: Optional[pd.Timestamp] = None
        self.baseline_reg_by_dimkey: Optional[pd.Series] = None

    def _make_dim_key(self, df: pd.DataFrame) -> pd.Series:
        return df[self.dim_cols].astype(str).agg("|".join, axis=1)

    def _split_dim_key(self, key: str) -> dict:
        parts = key.split("|")
        return {col: val for col, val in zip(self.dim_cols, parts)}

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["day_of_week"] = df[self.date_col].dt.dayofweek
        df["month"] = df[self.date_col].dt.month
        return df

    def _prepare_features(self, df: pd.DataFrame, dim_key_col: str, fit: bool = False) -> pd.DataFrame:
        df = self._add_time_features(df)
        dummies = pd.get_dummies(df[dim_key_col].astype(str), prefix="dim")
        df_feat = pd.concat(
            [df[[self.reg_col, "day_of_week", "month"]].reset_index(drop=True),
             dummies.reset_index(drop=True)],
            axis=1
        )

        if fit:
            self.feature_cols = df_feat.columns.tolist()
        else:
            for col in self.feature_cols:
                if col not in df_feat.columns:
                    df_feat[col] = 0
            df_feat = df_feat[self.feature_cols]

        return df_feat

    def fit(self, df_panel: pd.DataFrame):
        df = df_panel.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df = df.sort_values([self.date_col] + self.dim_cols)

        df["dim_key"] = self._make_dim_key(df)
        self.dim_keys = sorted(df["dim_key"].unique().tolist())
        self.last_date = df[self.date_col].max()

        # baseline regressor per dim_key = last observed value
        last_rows = df.sort_values(self.date_col).groupby("dim_key").tail(1)
        self.baseline_reg_by_dimkey = last_rows.set_index("dim_key")[self.reg_col]

        X = self._prepare_features(df, dim_key_col="dim_key", fit=True)
        y = df[self.target_col].values
        self.model.fit(X, y)

    def build_baseline_future_panel(self, horizon: int) -> pd.DataFrame:
        """
        Future [date, dim_cols...] panel with regressor = last observed per dim_key.
        """
        if self.last_date is None or self.baseline_reg_by_dimkey is None:
            raise ValueError("Call fit() before building baseline future panel.")

        rows = []
        for i in range(1, horizon + 1):
            d = self.last_date + timedelta(days=i)
            for key in self.dim_keys:
                base_reg = self.baseline_reg_by_dimkey.get(key, self.baseline_reg_by_dimkey.mean())
                dims = self._split_dim_key(key)
                row = {self.date_col: d, self.reg_col: base_reg}
                row.update(dims)
                rows.append(row)
        return pd.DataFrame(rows)

    def predict_for_panel(self, df_future_panel: pd.DataFrame) -> pd.DataFrame:
        df = df_future_panel.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df["dim_key"] = self._make_dim_key(df)
        X = self._prepare_features(df, dim_key_col="dim_key", fit=False)
        y_pred = self.model.predict(X)

        out = df.copy()
        out[self.target_col] = y_pred
        
        return out
