import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

try:
    from lightgbm import LGBMRegressor as LGBMTotalRegressor
except ImportError:
    LGBMTotalRegressor = None

# Prophet (newer package name) or fbprophet (older)
try:
    from prophet import Prophet
except ImportError:
    try:
        from fbprophet import Prophet  # type: ignore
    except ImportError:
        Prophet = None

from src.data_loader import (
    load_csv,
    infer_column_types,
    parse_dates,
    aggregate_daily_total,
    aggregate_daily_panel,
)
from src.eda_charts import (
    plot_overall_trend,
    plot_mom_wow,
    plot_dow_seasonality,
)
from src.modeler import PanelRegressorMulti
from src.scenario_engine import (
    apply_dim_regressor_overrides,
    solve_for_target_sum_global_multiplier,
)
from src.outlier_engine import (
    detect_outliers_daily,
    clean_outliers_daily,
    evaluate_outlier_impact,
)

st.set_page_config(
    page_title="Forecast360",
    page_icon="forecast360_icon.png",
    layout="wide",
)


# ---------------------------
# (Optional) BigQuery loader – hardcode creds & query
# ---------------------------

def load_bq_data() -> pd.DataFrame:
    """
    Stub for BigQuery source.
    - Hardcode your service account JSON path and query here.
    """
    # from google.cloud import bigquery
    # from google.oauth2 import service_account
    #
    # credentials = service_account.Credentials.from_service_account_file(
    #     "path/to/service_account.json"
    # )
    # client = bigquery.Client(credentials=credentials, project=credentials.project_id)
    #
    # query = """
    # SELECT
    #   date,
    #   source,
    #   campaign_type,
    #   spend,
    #   account_open
    # FROM `project.dataset.table`
    # """
    # df = client.query(query).to_dataframe()
    # return df

    raise NotImplementedError("BigQuery loader not configured. Fill load_bq_data() in app.py.")

def enforce_non_negative(df: pd.DataFrame, target_col: str):
    df[target_col] = df[target_col].clip(lower=0)
    return df

def to_int_forecast(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Round forecast values to nearest integer and cast to int64.
    Works in-place and returns the same DataFrame for convenience.
    """
    if target_col in df.columns:
        df[target_col] = df[target_col].clip(lower=0)
        df[target_col] = df[target_col].round().astype("int64")
    return df

# ---------------------------
# Header (title + logo on top)
# ---------------------------

col_left_img, col_title, col_right_img = st.columns([1, 4, 1])
with col_title:
    st.markdown("## Forecast360")
    st.caption("Multi-dimension, regressor-driven forecasting with what-if and fix Target.")

with col_left_img:
    # 🖼️ Image on the Left of "Forecast360"
    # Replace "assets/left_icon.png" with the path to your left image
    try:
        st.image("logo.png", width=120) 
    except Exception:
        st.write(" ") # Placeholder if image fails to load

with col_right_img:
    # 🖼️ Image on the Extreme Right of the Header
    # Replace "assets/logo.png" with the path to your right image (the original logo)
    try:
        st.image("csa_logo.png", use_container_width="always")
    except Exception:
        st.write(" ")


# ---------------------------
# Sidebar – data source + section navigation
# ---------------------------

st.sidebar.markdown("### Data Source")

data_source = st.sidebar.radio(
    "Choose data source",
    options=["CSV Upload"],
    # , "BigQuery (hardcoded)"],
    index=0,
)

uploaded_file = None
raw_df = None

if data_source == "CSV Upload":
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        raw_df = load_csv(uploaded_file)
else:
    if st.sidebar.button("Load from BigQuery"):
        try:
            raw_df = load_bq_data()
        except NotImplementedError as e:
            st.sidebar.error(str(e))

# Section (vertical tabs)
st.sidebar.markdown("---")
section = st.sidebar.radio(
    "Sections",
    options=[
        "Outlier Audit",
        "EDA & Lags",
        "Forecast & Performance",
        "What-If Drivers",
        "Reverse Target",
    ],
)


# ---------------------------
# Global configuration once data is loaded
# ---------------------------

if raw_df is not None:
    st.write("### Raw Data Preview")
    st.dataframe(raw_df.head())

    # Only pick date, target, horizon here (no dimension / regressor yet)
    if "df_total" not in st.session_state:
        date_candidates, numeric_cols, categorical_cols = infer_column_types(raw_df)

        with st.sidebar.expander("Global Columns", expanded=True):
            date_col = st.selectbox(
                "Date column",
                options=date_candidates if date_candidates else raw_df.columns.tolist(),
            )
            target_col = st.selectbox(
                "Target metric (to forecast)",
                options=numeric_cols,
            )
            horizon = st.number_input(
                "Forecast horizon (days)",
                min_value=7,
                max_value=60,
                value=15,
                step=1,
            )

        if st.sidebar.button("Prepare data"):
            with st.spinner("Preparing time series data..."):
                df_parsed = parse_dates(raw_df, date_col)
                df_total = aggregate_daily_total(df_parsed, date_col, target_col)

                st.session_state["df_parsed"] = df_parsed
                st.session_state["df_total"] = df_total
                st.session_state["date_col"] = date_col
                st.session_state["target_col"] = target_col
                st.session_state["horizon"] = horizon
                st.session_state["numeric_cols"] = numeric_cols
                st.session_state["categorical_cols"] = categorical_cols

                st.success("Data prepared successfully.")

elif "df_total" not in st.session_state:
    st.info("Please load data CSV Data and click **Prepare data**.")


# ------------------------------------------------------------------------------------
# MAIN SECTIONS
# ------------------------------------------------------------------------------------

if "df_total" in st.session_state:
    df_total = st.session_state["df_total"]
    df_parsed = st.session_state["df_parsed"]
    date_col = st.session_state["date_col"]
    target_col = st.session_state["target_col"]
    horizon = st.session_state["horizon"]
    numeric_cols = st.session_state["numeric_cols"]
    categorical_cols = st.session_state["categorical_cols"]

    # Decide whether to use raw data or exclude outlier days based on Outlier Audit
        # Decide whether to use raw / exclude / winsorized data based on Outlier Audit
    clean_mode = st.session_state.get("forecast_clean_mode", "raw")  # "raw" | "exclude" | "winsor"

    df_total_used = df_total.copy()
    df_parsed_used = df_parsed.copy()

    if clean_mode == "exclude" and "df_outliers_daily" in st.session_state:
        df_out = st.session_state["df_outliers_daily"]
        # Keep dates that are NOT flagged as outliers
        valid_dates = set(df_out.loc[~df_out["outlier_any"], date_col])
        df_total_used = df_total[df_total[date_col].isin(valid_dates)].copy()
        df_parsed_used = df_parsed[df_parsed[date_col].isin(valid_dates)].copy()
        clean_msg = (
            f"Using **cleaned data (exclude outlier days)** for EDA & forecasting: "
            f"{df_total_used[date_col].nunique()} days kept out of {df_total[date_col].nunique()}."
        )

    elif clean_mode == "winsor" and "df_total_winsor" in st.session_state and "df_parsed_winsor" in st.session_state:
        # Use winsorized series prepared in Outlier Audit
        df_total_used = st.session_state["df_total_winsor"].copy()
        df_parsed_used = st.session_state["df_parsed_winsor"].copy()
        clean_msg = (
            "Using **winsorized data** for EDA & forecasting "
            "(spikes capped, days kept)."
        )

    elif clean_mode == "exclude" and "df_outliers_daily" not in st.session_state:
        clean_msg = (
            "Forecast clean mode is **exclude outliers**, but Outlier Audit has not been run yet. "
            "Currently using raw data; run Outlier Audit and apply a cleaning strategy."
        )
    elif clean_mode == "winsor" and (
        "df_total_winsor" not in st.session_state or "df_parsed_winsor" not in st.session_state
    ):
        clean_msg = (
            "Forecast clean mode is **winsorized**, but winsorized series are not available yet. "
            "Run Outlier Audit → Evaluate → Apply for forecasting."
        )
    else:
        clean_msg = "Using **raw data** for EDA & forecasting (all days included)."


    st.markdown(
        f"**Original date range:** {df_total[date_col].min().date()} → {df_total[date_col].max().date()} | "
        f"**Original days:** {len(df_total)}"
    )
    st.markdown(
        f"**Effective date range used now:** "
        f"{df_total_used[date_col].min().date()} → {df_total_used[date_col].max().date()} | "
        f"**Days used:** {len(df_total_used)}"
    )
    st.info(clean_msg)


    # ==================================================================================
    # 0️⃣ Outlier Audit – detect, visualize, clean, and evaluate impact
    # ==================================================================================
    if section == "Outlier Audit":
        st.subheader("Outlier Audit (before forecasting)")

        st.markdown(
            "This step checks for spikes/drops in your data that can distort the model. "
            "We detect outliers, show their impact, and let you test different cleaning options."
        )

        # Choose a regressor (optional) to use in residual & scatter analysis
        reg_candidates = [c for c in numeric_cols if c != target_col]
        reg_for_outlier = None
        if reg_candidates:
            reg_for_outlier = st.selectbox(
                "Optional: pick a regressor/driver for outlier analysis (e.g. spends)",
                options=["(None)"] + reg_candidates,
                index=1 if len(reg_candidates) > 0 else 0,
            )
            if reg_for_outlier == "(None)":
                reg_for_outlier = None
        else:
            st.info("No extra numeric columns found for regressor-based outlier analysis.")

        if st.button("Run Outlier Detection"):
            with st.spinner("Detecting outliers on daily series..."):
                # Build daily df with optional regressor
                if reg_for_outlier is not None:
                    reg_daily = (
                        df_parsed[[date_col, reg_for_outlier]]
                        .groupby(date_col, as_index=False)
                        .sum(numeric_only=True)
                    )
                    df_daily = df_total[[date_col, target_col]].merge(
                        reg_daily, on=date_col, how="left"
                    )
                else:
                    df_daily = df_total[[date_col, target_col]].copy()

                df_out = detect_outliers_daily(
                    df_daily,
                    date_col=date_col,
                    target_col=target_col,
                    reg_col=reg_for_outlier,
                    rolling_window=7,
                )
                st.session_state["df_outliers_daily"] = df_out
                st.session_state["reg_for_outlier"] = reg_for_outlier
                st.success("Outlier detection completed.")

        if "df_outliers_daily" in st.session_state:
            df_out = st.session_state["df_outliers_daily"]
            reg_for_outlier = st.session_state.get("reg_for_outlier", None)

            st.markdown("### Outlier Summary")

            total_days = len(df_out)
            out_days = int(df_out["outlier_any"].sum())
            pct_days = (out_days / total_days * 100) if total_days > 0 else 0

            col_s1, col_s2, col_s3 = st.columns(3)
            with col_s1:
                st.metric("Total days", f"{total_days}")
            with col_s2:
                st.metric("Days with outliers", f"{out_days}")
            with col_s3:
                st.metric("Share of days with outliers", f"{pct_days:.1f}%")

            # Breakdown by reason
            reason_counts = pd.DataFrame({
                "target_iqr": [df_out["outlier_target_iqr"].sum()],
                "target_rolling": [df_out["outlier_target_rolling"].sum()],
                "reg_iqr": [df_out["outlier_reg_iqr"].sum()],
                "resid": [df_out["outlier_resid"].sum()],
            }).T.reset_index()
            reason_counts.columns = ["reason", "count"]
            st.write("**How many days are flagged by each method:**")
            st.dataframe(reason_counts)

            # --- Time-series chart with outliers highlighted ---
            st.markdown("### Target over time with outliers highlighted")

            df_plot = df_out.copy()
            df_plot[date_col] = pd.to_datetime(df_plot[date_col])
            df_plot = df_plot.sort_values(date_col)

            # Base line chart (all normal data)
            fig_ts = px.line(
                df_plot,
                x=date_col,
                y=target_col,
                title=f"{target_col} Over Time (Outliers Highlighted)",
            )

            # Add red markers only for outliers
            outliers = df_plot[df_plot["outlier_any"] == True]

            fig_ts.add_scatter(
                x=outliers[date_col],
                y=outliers[target_col],
                mode="markers",
                marker=dict(color="red", size=9, symbol="circle"),
                name="Outlier",
            )

            # Improve readability
            fig_ts.update_traces(line=dict(width=2))
            fig_ts.update_layout(
                legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis_title="Date",
                yaxis_title=target_col,
            )
            fig_ts.update_xaxes(type="date")

            st.plotly_chart(fig_ts, use_container_width=True)

            # --- Scatter regressor vs target (if reg exists) ---
            if reg_for_outlier is not None and reg_for_outlier in df_out.columns:
                st.markdown("### Regressor vs target (outliers in red)")
                fig_sc = px.scatter(
                    df_out,
                    x=reg_for_outlier,
                    y=target_col,
                    color="outlier_any",
                    color_discrete_map={False: "blue", True: "red"},
                    title=f"{target_col} vs {reg_for_outlier} (flagged outliers in red)",
                    labels={"outlier_any": "Is outlier"},
                )
                st.plotly_chart(fig_sc, use_container_width=True)

            st.markdown("---")
            st.markdown("### Test cleaning strategies and see impact on a simple model")

            strategy = st.selectbox(
                "Choose outlier treatment strategy",
                options=["keep", "winsorize", "remove", "rolling_mean"],
                help=(
                    "keep: no change; winsorize: cap extreme spikes; "
                    "remove: drop outlier days; rolling_mean: smooth peaks using moving average"
                ),
            )

            if st.button("Evaluate impact (Raw vs Cleaned)"):
                with st.spinner("Creating cleaned series and evaluating impact..."):
                    df_clean = clean_outliers_daily(
                        df_out,
                        date_col=date_col,
                        target_col=target_col,
                        reg_col=reg_for_outlier,
                        strategy=strategy,
                        rolling_window=7,
                    )

                    metrics = evaluate_outlier_impact(
                        df_raw=df_out,
                        df_clean=df_clean,
                        target_col=target_col,
                        reg_col=reg_for_outlier,
                    )

                    st.session_state["df_outliers_cleaned_daily"] = df_clean
                    st.session_state["outlier_clean_strategy"] = strategy

                    raw_m = metrics["raw"]
                    cln_m = metrics["clean"]

                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric("Raw R²", f"{raw_m['r2']:.3f}" if not np.isnan(raw_m["r2"]) else "NA")
                    with c2:
                        st.metric("Cleaned R²", f"{cln_m['r2']:.3f}" if not np.isnan(cln_m["r2"]) else "NA",
                                  delta=(f"{cln_m['r2'] - raw_m['r2']:+.3f}"
                                         if not np.isnan(raw_m["r2"]) and not np.isnan(cln_m["r2"]) else None))
                    with c3:
                        st.metric(
                            "RMSE change",
                            f"{cln_m['rmse']:.2f}" if not np.isnan(cln_m["rmse"]) else "NA",
                            delta=(f"{cln_m['rmse'] - raw_m['rmse']:+.2f}"
                                   if not np.isnan(raw_m["rmse"]) and not np.isnan(cln_m["rmse"]) else None),
                        )

                    # st.write("**Raw vs cleaned model metrics:**")
                    # st.json(metrics)

                    st.info(
                        "This is a simple daily model (target ~ regressor or lag-1 target). "
                        "If cleaned data clearly improves R² or lowers RMSE/MAE, it's a strong signal "
                        "that cleaning outliers before forecasting will lead to more stable forecasts."
                    )

            if "df_outliers_cleaned_daily" in st.session_state:
                st.markdown("### Cleaned daily series preview")
                st.dataframe(st.session_state["df_outliers_cleaned_daily"].head())

            st.markdown("---")
            st.markdown("### Apply this audit to forecasting?")

            forecast_mode = st.radio(
                "Forecasting mode",
                [
                    "Use all days (raw)",
                    "Exclude outlier days in all models",
                    "Use winsorized values (cap spikes, keep days)",
                ],
                help=(
                    "- **Use all days (raw)**: model sees all dates exactly as in the file.\n"
                    "- **Exclude outlier days**: dates flagged as outliers are removed from EDA & model training.\n"
                    "- **Use winsorized values**: extreme spikes are capped at ~95th percentile, but days are kept."
                ),
            )

            if st.button("Apply for forecasting"):
                # Store the selected mode as a string
                if forecast_mode == "Use all days (raw)":
                    st.session_state["forecast_clean_mode"] = "raw"
                elif forecast_mode == "Exclude outlier days in all models":
                    st.session_state["forecast_clean_mode"] = "exclude"
                else:
                    st.session_state["forecast_clean_mode"] = "winsor"

                    # Pre-compute winsorized daily series & map back to df_total/df_parsed
                    if "df_outliers_daily" in st.session_state:
                        df_out = st.session_state["df_outliers_daily"]
                        df_wins = clean_outliers_daily(
                            df_out,
                            date_col=date_col,
                            target_col=target_col,
                            reg_col=st.session_state.get("reg_for_outlier", None),
                            strategy="winsorize",
                            rolling_window=7,
                        )
                        st.session_state["df_outliers_winsor_daily"] = df_wins

                        # Build a winsorized version of df_total (daily aggregate)
                        df_total = st.session_state["df_total"]
                        df_total_w = df_total.merge(
                            df_wins[[date_col, target_col]],
                            on=date_col,
                            how="left",
                            suffixes=("", "_clean"),
                        )
                        # overwrite target with cleaned value when available
                        df_total_w[target_col] = df_total_w[f"{target_col}_clean"].fillna(
                            df_total_w[target_col]
                        )
                        df_total_w.drop(columns=[f"{target_col}_clean"], inplace=True)
                        st.session_state["df_total_winsor"] = df_total_w

                        # Map winsorized target (and regressor if used) back to row-level df_parsed
                        df_parsed = st.session_state["df_parsed"].copy()

                        # factor for target
                        df_merge_t = df_out[[date_col, target_col]].merge(
                            df_wins[[date_col, target_col]],
                            on=date_col,
                            suffixes=("_orig", "_clean"),
                        )
                        df_merge_t["factor_target"] = (
                            df_merge_t[f"{target_col}_clean"]
                            / df_merge_t[f"{target_col}_orig"].replace(0, np.nan)
                        )
                        df_merge_t["factor_target"] = (
                            df_merge_t["factor_target"]
                            .replace([np.inf, -np.inf], np.nan)
                            .fillna(1.0)
                        )

                        df_parsed = df_parsed.merge(
                            df_merge_t[[date_col, "factor_target"]],
                            on=date_col,
                            how="left",
                        )
                        df_parsed["factor_target"] = df_parsed["factor_target"].fillna(1.0)
                        df_parsed[target_col] = df_parsed[target_col] * df_parsed["factor_target"]
                        df_parsed.drop(columns=["factor_target"], inplace=True)

                        # Optional: if regressor used in outlier audit exists, scale it too
                        reg_for_outlier = st.session_state.get("reg_for_outlier", None)
                        if reg_for_outlier is not None and reg_for_outlier in df_out.columns:
                            df_merge_r = df_out[[date_col, reg_for_outlier]].merge(
                                df_wins[[date_col, reg_for_outlier]],
                                on=date_col,
                                suffixes=("_orig", "_clean"),
                            )
                            df_merge_r["factor_reg"] = (
                                df_merge_r[f"{reg_for_outlier}_clean"]
                                / df_merge_r[f"{reg_for_outlier}_orig"].replace(0, np.nan)
                            )
                            df_merge_r["factor_reg"] = (
                                df_merge_r["factor_reg"]
                                .replace([np.inf, -np.inf], np.nan)
                                .fillna(1.0)
                            )

                            df_parsed = df_parsed.merge(
                                df_merge_r[[date_col, "factor_reg"]],
                                on=date_col,
                                how="left",
                            )
                            df_parsed["factor_reg"] = df_parsed["factor_reg"].fillna(1.0)
                            df_parsed[reg_for_outlier] = (
                                df_parsed[reg_for_outlier] * df_parsed["factor_reg"]
                            )
                            df_parsed.drop(columns=["factor_reg"], inplace=True)

                        st.session_state["df_parsed_winsor"] = df_parsed

                st.success(
                    "Forecasting mode updated. "
                    "Go to 'Forecast & Performance' and retrain the model to use this setting."
                )
        
    # ==================================================================================
    # 1️⃣ EDA & Lags
    # ==================================================================================
    if section == "EDA & Lags":
        st.subheader("Daily Trend")
        st.plotly_chart(
            plot_overall_trend(df_total_used, date_col, target_col),
            use_container_width=True,
        )

        # Weekly & Monthly
        st.subheader("Weekly & Monthly Trend")

        # ----- Build weekly summary -----
        df_weekly = df_total_used.copy()
        df_weekly["week_start"] = df_weekly[date_col].dt.to_period("W").dt.start_time
        weekly = (
            df_weekly.groupby("week_start", as_index=False)[target_col]
            .sum().round(0)
            .sort_values("week_start")
        )
        weekly["WoW_pct"] = weekly[target_col].pct_change() * 100
        weekly["week_label"] = weekly["week_start"].dt.strftime("%Y-%m-%d")
        weekly["WoW_direction"] = np.where(weekly["WoW_pct"] >= 0, "Up vs last week", "Down vs last week")

        # ----- Build monthly summary -----
        df_monthly = df_total_used.copy()
        df_monthly["month_start"] = df_monthly[date_col].dt.to_period("M").dt.to_timestamp()
        monthly = (
            df_monthly.groupby("month_start", as_index=False)[target_col]
            .sum().round(0)
            .sort_values("month_start")
        )
        monthly["MoM_pct"] = monthly[target_col].pct_change() * 100
        monthly["month_label"] = df_monthly["month_start"].dt.strftime("%b %Y")
        monthly["MoM_direction"] = np.where(monthly["MoM_pct"] >= 0, "Up vs last month", "Down vs last month")

        # ----- KPI cards -----
        c_kpi1, c_kpi2 = st.columns(2)

        if not weekly.empty:
            last_week_val = weekly[target_col].iloc[-1]
            last_week_pct = weekly["WoW_pct"].iloc[-1]
            with c_kpi1:
                st.metric(
                    label="Last week total",
                    value=f"{last_week_val:,.0f}",
                    delta=f"{last_week_pct:+.1f}%" if not np.isnan(last_week_pct) else None,
                    help="Compared to previous week",
                )
        else:
            with c_kpi1:
                st.metric("Last week total", "NA")

        if not monthly.empty:
            last_month_val = monthly[target_col].iloc[-1]
            last_month_pct = monthly["MoM_pct"].iloc[-1]
            with c_kpi2:
                st.metric(
                    label="Last month total",
                    value=f"{last_month_val:,.0f}",
                    delta=f"{last_month_pct:+.1f}%" if not np.isnan(last_month_pct) else None,
                    help="Compared to previous month",
                )
        else:
            with c_kpi2:
                st.metric("Last month total", "NA")

        # ----- Charts: weekly & monthly bars with up/down colouring -----
        c1, c2 = st.columns(2)

        with c1:
            if len(weekly) > 0:
                fig_w = px.bar(
                    weekly,
                    x="week_start",
                    y=target_col,
                    color="WoW_direction",
                    title="Weekly Trend (with WoW change)",
                    hover_data={
                        "week_label": True,
                        target_col: ":,.0f",
                        "WoW_pct": ":+.1f",
                        "WoW_direction": False,
                        "week_start": False,
                    },
                    labels={
                        "week_start": "Week start",
                        target_col: target_col,
                        "WoW_direction": "",
                    },
                )
                fig_w.update_xaxes(title_text="Week")
                fig_w.update_yaxes(title_text=target_col)
                st.plotly_chart(fig_w, use_container_width=True)
            else:
                st.info("Not enough data for weekly aggregation.")

        with c2:
            if len(monthly) > 0:
                fig_m = px.bar(
                    monthly,
                    x="month_start",
                    y=target_col,
                    color="MoM_direction",
                    title="Monthly Trend (with MoM change)",
                    hover_data={
                        "month_label": True,
                        target_col: ":,.0f",
                        "MoM_pct": ":+.1f",
                        "MoM_direction": False,
                        "month_start": False,
                    },
                    labels={
                        "month_start": "Month",
                        target_col: target_col,
                        "MoM_direction": "",
                    },
                )
                fig_m.update_xaxes(title_text="Month")
                fig_m.update_yaxes(title_text=target_col)
                st.plotly_chart(fig_m, use_container_width=True)
            else:
                st.info("Not enough data for monthly aggregation.")

        st.subheader("Seasonality (Day-of-Week)")
        st.plotly_chart(
            plot_dow_seasonality(df_total_used, date_col, target_col),
            use_container_width=True,
        )

        # ---- Simple, business-level pattern insights ----
        # st.subheader("Key Behaviour Insights")
###### Need to verify the logic
        # 1) Overall growth
        # df_sorted = df_total_used.sort_values(date_col)
        # first_val = df_sorted[target_col].iloc[0]
        # last_val = df_sorted[target_col].iloc[-1]
        # total_change_pct = (
        #     (last_val - first_val) / first_val * 100 if first_val != 0 else np.nan
        # )

        # days = (df_sorted[date_col].iloc[-1] - df_sorted[date_col].iloc[0]).days or 1
        # monthly_factor = (last_val / first_val) ** (30 / days) if first_val > 0 else np.nan
        # monthly_growth_pct = (monthly_factor - 1) * 100 if not np.isnan(monthly_factor) else np.nan

        # growth_line = f"- Overall change: **{total_change_pct:+.1f}%** between start and end of period."
        # if not np.isnan(monthly_growth_pct):
        #     growth_line += f" Approx monthly growth rate: **{monthly_growth_pct:+.1f}%**."

        # # 2) Day-of-week pattern
        # df_dow = df_total_used.copy()
        # df_dow["day_of_week"] = df_dow[date_col].dt.day_name()
        # dow_stats = df_dow.groupby("day_of_week")[target_col].mean().reset_index()
        # dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        # dow_stats["day_of_week"] = pd.Categorical(dow_stats["day_of_week"], categories=dow_order, ordered=True)
        # dow_stats = dow_stats.sort_values("day_of_week")

        # if not dow_stats.empty:
        #     best_day = dow_stats.iloc[dow_stats[target_col].idxmax()]["day_of_week"]
        #     worst_day = dow_stats.iloc[dow_stats[target_col].idxmin()]["day_of_week"]
        #     avg_level = dow_stats[target_col].mean()
        #     best_uplift = (dow_stats[target_col].max() - avg_level) / avg_level * 100 if avg_level != 0 else np.nan
        #     worst_drop = (dow_stats[target_col].min() - avg_level) / avg_level * 100 if avg_level != 0 else np.nan

        #     dow_line = (
        #         f"- Best day: **{best_day}** (about {best_uplift:+.1f}% vs weekly average).  \n"
        #         f"- Lowest day: **{worst_day}** (about {worst_drop:+.1f}% vs weekly average)."
        #     )
        # else:
        #     dow_line = "- Not enough data to compute weekday patterns."

        # # 3) Weekend vs weekday comparison
        # if not dow_stats.empty:
        #     weekday_mask = dow_stats["day_of_week"].isin(dow_order[:5])
        #     weekend_mask = dow_stats["day_of_week"].isin(dow_order[5:])

        #     weekday_mean = dow_stats.loc[weekday_mask, target_col].mean()
        #     weekend_mean = dow_stats.loc[weekend_mask, target_col].mean()

        #     if weekday_mean > 0 and not np.isnan(weekend_mean):
        #         weekend_uplift = (weekend_mean - weekday_mean) / weekday_mean * 100
        #         wend_line = (
        #             f"- Weekend vs weekday: weekends are **{weekend_uplift:+.1f}%** "
        #             f"vs weekday average."
        #         )
        #     else:
        #         wend_line = "- Weekend vs weekday pattern not clear."
        # else:
        #     wend_line = ""

        # st.markdown(growth_line)
        # st.markdown(dow_line)
        # if wend_line:
        #     st.markdown(wend_line)

        # # Optional: show weekly pattern bar as part of insights
        # if not dow_stats.empty:
        #     fig_dow_bar = px.bar(
        #         dow_stats,
        #         x="day_of_week",
        #         y=target_col,
        #         title=f"Average {target_col} by Day of Week",
        #     )
        #     st.plotly_chart(fig_dow_bar, use_container_width=True)

        # st.info(
        #     "You can use these insights to plan campaigns: concentrate spends on stronger days, "
        #     "and use weaker days for experimentation or cost-efficient acquisition."
        # )
############# 
        # ---- Dimension impact on target (pie chart) ----
        st.subheader("Dimension Impact on Target")

        if categorical_cols:
            dim_for_impact = st.selectbox(
                "Select dimension to see its contribution to target",
                options=categorical_cols,
            )

            dim_df = df_parsed_used[[date_col, dim_for_impact, target_col]].copy()
            dim_agg = (
                dim_df.groupby(dim_for_impact, as_index=False)[target_col]
                .sum().round(0)
                .sort_values(target_col, ascending=False)
            )
            dim_agg["share_pct"] = dim_agg[target_col] / dim_agg[target_col].sum() * 100

            fig_pie = px.pie(
                dim_agg,
                names=dim_for_impact,
                values=target_col,
                title=f"Contribution to {target_col} by {dim_for_impact}",
                hole=0.3,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            st.write("**Dimension split table:**")
            st.dataframe(dim_agg)

        else:
            st.info("No categorical columns found to show dimension impact on target.")

        # ---- Lag effect: regressor -> target (with log scaling on regressor) ----
        # st.subheader("Lag Effect: Regressor ➜ Target")

        # reg_candidates = [c for c in numeric_cols if c != target_col]
        # if not reg_candidates:
        #     st.info("No additional numeric columns found for lag analysis.")
        # else:
        #     reg_for_lag = st.selectbox(
        #         "Select regressor/driver for lag effect (e.g. spend)",
        #         options=reg_candidates,
        #     )

        #     # aggregate regressor daily
        #     reg_daily = (
        #         df_parsed_used[[date_col, reg_for_lag]]
        #         .groupby(date_col, as_index=False)
        #         .sum(numeric_only=True)
        #     )

        #     df_lag_base = df_total_used.merge(reg_daily, on=date_col, how="inner")

        #     max_lag = min(30, len(df_lag_base) - 1)
        #     if max_lag < 1:
        #         st.warning("Not enough data points for lag analysis.")
        #     else:
        #         lag_k = st.slider(
        #             "Select lag (days) for regressor ➜ target",
        #             min_value=1,
        #             max_value=max_lag,
        #             value=7,
        #             step=1,
        #             help="Lag k means regressor(t-k) vs target(t). "
        #                  "Example: if k=3, spend today impacts account opens after ~3 days.",
        #         )

        #         df_lag = df_lag_base.copy()
        #         lag_col = f"{reg_for_lag}_lag_{lag_k}"
        #         df_lag[lag_col] = df_lag[reg_for_lag].shift(lag_k)
        #         df_lag = df_lag.dropna()

        #         if df_lag.empty:
        #             st.warning("Not enough overlapping data after applying lag.")
        #         else:
        #             corr_val = df_lag[target_col].corr(df_lag[lag_col])
        #             st.caption(
        #                 f"Correlation between `{lag_col}` (regressor at t-{lag_k}) and `{target_col}` at t: "
        #                 f"**{corr_val:.3f}**.  \n"
        #                 f"Interpretation: If you change **{reg_for_lag}** today, you typically see impact on "
        #                 f"**{target_col}** around **{lag_k} days later** (higher |corr| ⇒ stronger effect)."
        #             )

        #             # Scatter: regressor(t-k) vs target(t)
        #             fig_lag_scatter = px.scatter(
        #                 df_lag,
        #                 x=lag_col,
        #                 y=target_col,
        #                 trendline="ols",
        #                 title=f"Lag-{lag_k}: {reg_for_lag}(t-{lag_k}) vs {target_col}(t)",
        #                 labels={lag_col: f"{reg_for_lag} (t-{lag_k})", target_col: target_col},
        #             )
        #             st.plotly_chart(fig_lag_scatter, use_container_width=True)

                    # Time-series comparison with log scaling on regressor
                    # df_lag_line = df_lag.copy()
                    # lag_log_col = f"{lag_col}_log"
                    # df_lag_line[lag_log_col] = np.log1p(df_lag_line[lag_col])

                    # fig_lag_line = px.line(
                    #     df_lag_line,
                    #     x=date_col,
                    #     y=[target_col, lag_log_col],
                    #     title=(
                    #         f"{target_col}(t) vs log(1 + {reg_for_lag}(t-{lag_k})) over time "
                    #         "(log scale applied to regressor for visibility)"
                    #     ),
                    #     labels={
                    #         target_col: target_col,
                    #         lag_log_col: f"log(1 + {reg_for_lag}(t-{lag_k}))"
                    #     },
                    # )
                    # st.plotly_chart(fig_lag_line, use_container_width=True)

    # ==================================================================================
    # 2️⃣ Forecast & Performance – overall, by dim/reg; train-test split
    # ==================================================================================
    elif section == "Forecast & Performance":
        st.subheader("Train/Test Split & Baseline Forecast")

        # Choose modeling dimensions & regressor *here*
        with st.expander("Modeling columns (used for forecast & scenarios)", expanded=True):
            if categorical_cols:
                dim_cols = st.multiselect(
                    "Dimension columns (e.g. source, campaign_type)",
                    options=categorical_cols,
                    max_selections=2,
                    help="Pick up to 2 dimensions for breakdown and scenario analysis.",
                )
            else:
                dim_cols = []

            reg_candidates = [c for c in numeric_cols if c != target_col]
            if reg_candidates:
                reg_col = st.selectbox(
                    "Regressor / driver (e.g. spend)",
                    options=reg_candidates,
                )
            else:
                reg_col = None
                st.warning("No extra numeric columns for regressor/driver. Add a spend/driver metric to use scenarios.")

        if not dim_cols or reg_col is None:
            st.info("Select at least one dimension and a regressor to train the model.")
        else:
            # Train-test split date
            min_date = df_total[date_col].min().date()
            max_date = df_total[date_col].max().date()
            default_split = max_date
            split_date = st.date_input(
                "Train data up to (inclusive)",
                value=default_split,
                min_value=min_date,
                max_value=max_date,
                help="Data after this date will be used to evaluate performance (if available).",
            )

            if st.button("Train Model & Generate Forecast"):
                with st.spinner("Training panel model & forecasting..."):
                    df_panel = aggregate_daily_panel(
                        df_parsed_used, date_col, dim_cols, target_col, reg_col
                    )
                    df_panel[date_col] = pd.to_datetime(df_panel[date_col])

                    train_mask = df_panel[date_col].dt.date <= split_date
                    test_mask = df_panel[date_col].dt.date > split_date

                    train_panel = df_panel[train_mask]
                    test_panel = df_panel[test_mask]

                    model = PanelRegressorMulti(
                        date_col=date_col,
                        dim_cols=dim_cols,
                        target_col=target_col,
                        reg_col=reg_col,
                    )
                    model.fit(train_panel)

                    # test performance
                    if test_panel.empty:
                        test_preds_panel = None
                    else:
                        test_preds_panel = model.predict_for_panel(test_panel)
                        test_preds_panel[target_col] = test_preds_panel[target_col].clip(lower=0)

                    # future forecast
                    baseline_future_panel = model.build_baseline_future_panel(horizon)
                    baseline_preds_panel = model.predict_for_panel(baseline_future_panel)
                    baseline_preds_panel[target_col] = baseline_preds_panel[target_col].clip(lower=0)
                    baseline_forecast = (
                        baseline_preds_panel[[date_col, target_col]]
                        .groupby(date_col, as_index=False)
                        .sum().round(0)
                    )
                    # baseline_forecast[target_col] = baseline_forecast[target_col].clip(lower=0)
                    baseline_forecast = to_int_forecast(baseline_forecast, target_col)

                    # Save in session for scenarios
                    st.session_state["df_panel"] = df_panel
                    st.session_state["dim_cols_model"] = dim_cols
                    st.session_state["reg_col_model"] = reg_col
                    st.session_state["model"] = model
                    st.session_state["baseline_future_panel"] = baseline_future_panel
                    st.session_state["baseline_preds_panel"] = baseline_preds_panel
                    st.session_state["baseline_forecast"] = baseline_forecast
                    st.session_state["test_panel"] = test_panel
                    st.session_state["test_preds_panel"] = test_preds_panel
                    st.session_state["split_date"] = split_date

                    st.success("Model trained & baseline forecast generated.")

        # --- show results if available ---
        if "baseline_forecast" in st.session_state:
            df_panel = st.session_state["df_panel"]
            dim_cols_model = st.session_state["dim_cols_model"]
            reg_col_model = st.session_state["reg_col_model"]
            model: PanelRegressorMulti = st.session_state["model"]
            baseline_future_panel = st.session_state["baseline_future_panel"]
            baseline_preds_panel = st.session_state["baseline_preds_panel"]
            baseline_forecast = st.session_state["baseline_forecast"]
            test_panel = st.session_state["test_panel"]
            test_preds_panel = st.session_state["test_preds_panel"]
            split_date = st.session_state["split_date"]

            # --- Overall forecast chart ---
            hist = df_total_used.copy()
            hist["type"] = "History"
            fc = baseline_forecast.copy()
            fc["type"] = "Future forecast"

            combined = pd.concat(
                [hist[[date_col, target_col, "type"]], fc[[date_col, target_col, "type"]]]
            )

            fig = px.line(
                combined,
                x=date_col,
                y=target_col,
                color="type",
                title="History vs Forecast (overall)",
            )
            st.plotly_chart(fig, use_container_width=True)

            # --- Performance (backtest) ---
            if test_preds_panel is not None and not test_preds_panel.empty:
                actual_test_total = (
                    test_panel[[date_col, target_col]]
                    .groupby(date_col, as_index=False)
                    .sum().round(0)
                )
                pred_test_total = (
                    test_preds_panel[[date_col, target_col]]
                    .groupby(date_col, as_index=False)
                    .sum().round(0)
                )
                pred_test_total = to_int_forecast(pred_test_total, target_col)

                merged = actual_test_total.merge(
                    pred_test_total, on=date_col, suffixes=("_actual", "_pred")
                )
                merged["ape"] = (
                    (merged[f"{target_col}_pred"] - merged[f"{target_col}_actual"]).abs()
                    / merged[f"{target_col}_actual"].replace(0, np.nan)
                )

                mape = merged["ape"].mean() * 100
                rmse = np.sqrt(
                    ((merged[f"{target_col}_pred"] - merged[f"{target_col}_actual"]) ** 2).mean()
                )

                st.subheader("Train/Test Performance (backtest)")
                st.caption(f"Train up to: **{split_date}** | Test from: **{split_date}** onward")

                col_p1, col_p2 = st.columns(2)
                with col_p1:
                    st.metric("MAPE (%)", f"{mape:.2f}")
                with col_p2:
                    st.metric("RMSE", f"{rmse:,.2f}")

                fig_test = px.line(
                    merged,
                    x=date_col,
                    y=[f"{target_col}_actual", f"{target_col}_pred"],
                    title="Actual vs Predicted on Test Period (overall)",
                )
                st.plotly_chart(fig_test, use_container_width=True)

            # --- Breakdown by dimension & regressor ---
            st.subheader("Forecast Breakdown by Dimension & Regressor")

            # KPI: last <horizon> days vs next <horizon> days
            try:
                # df_total_used is the effective history (raw or cleaned)
                hist_sorted = df_total_used.sort_values(date_col)
                last_hist_block = hist_sorted.tail(horizon)
                last_hist_sum = float(last_hist_block[target_col].sum())

                next_forecast_sum = float(baseline_forecast[target_col].sum())
                abs_delta = next_forecast_sum - last_hist_sum
                pct_delta = (
                    (abs_delta / last_hist_sum * 100.0)
                    if last_hist_sum > 0
                    else float("nan")
                )

                k1, k2, k3 = st.columns(3)
                with k1:
                    st.metric(
                        f"Last {horizon} days actual {target_col}",
                        f"{last_hist_sum:,.0f}",
                    )
                with k2:
                    st.metric(
                        f"Next {horizon} days forecast {target_col}",
                        f"{next_forecast_sum:,.0f}",
                        delta=f"{abs_delta:,.0f}",
                    )
                with k3:
                    st.metric(
                        "% change (forecast vs last block)",
                        f"{pct_delta:+.1f}%" if not np.isnan(pct_delta) else "NA",
                    )
            except Exception:
                # Fail silently – rest of the section still works
                pass

            dim_group_cols = dim_cols_model.copy()

            if dim_group_cols:
                forecast_dim_break = (
                    baseline_preds_panel[dim_group_cols + [target_col]]
                    .groupby(dim_group_cols, as_index=False)
                    .sum().round(0)
                )
                st.write("**Forecast contribution by dimension(s)**")
                st.dataframe(forecast_dim_break)

                if len(dim_group_cols) == 1:
                    fig_dim = px.bar(
                        forecast_dim_break,
                        x=dim_group_cols[0],
                        y=target_col,
                        title="Forecast by dimension",
                    )
                    st.plotly_chart(fig_dim, use_container_width=True)

                reg_summary = (
                    baseline_preds_panel[dim_group_cols + [reg_col_model]]
                    .groupby(dim_group_cols, as_index=False)
                    .sum().round(0)
                )
                st.write(
                    f"**Regressor (driver `{reg_col_model}`) totals over forecast horizon by dimension(s)**"
                )
                st.dataframe(reg_summary)
            else:
                st.info("No dimension columns selected for breakdown.")

        # ==================================================================================
    # 3️⃣ What-If Drivers – change regressor by dimension → impact on forecast & CPA
    # ==================================================================================
    elif section == "What-If Drivers":
        if "baseline_future_panel" not in st.session_state:
            st.warning("Please train the model and generate forecast in 'Forecast & Performance' first.")
        else:
            st.subheader("What-If: Change spends by dimension → see impact on forecast & CPA")

            df_panel = st.session_state["df_panel"]
            dim_cols_model = st.session_state["dim_cols_model"]
            reg_col_model = st.session_state["reg_col_model"]
            model: PanelRegressorMulti = st.session_state["model"]
            baseline_future_panel = st.session_state["baseline_future_panel"]
            baseline_preds_panel = st.session_state["baseline_preds_panel"]
            baseline_forecast = st.session_state["baseline_forecast"]

            hist = st.session_state["df_total"].copy()
            hist["type"] = "History"

            if not dim_cols_model:
                st.error("Model was trained without dimensions. Please retrain with at least one dimension.")
            else:
                # choose which dimension column to play with (if >1)
                dim_for_scenario = st.selectbox(
                    "Select dimension column for what-if",
                    options=dim_cols_model,
                )

                dim_values = (
                    baseline_future_panel[dim_for_scenario]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
                dim_values = sorted(dim_values)

                st.caption(
                    f"Scenario uses regressor/driver: **{reg_col_model}**  \n"
                    f"Panel level: [{date_col}, {', '.join(dim_cols_model)}]"
                )

                selected_dims = st.multiselect(
                    f"Select {dim_for_scenario} values to change spends for",
                    options=dim_values,
                )

                # Build % change sliders
                dim_multipliers = {}
                if selected_dims:
                    st.write(
                        f"Set **% change** in `{reg_col_model}` per day for each selected {dim_for_scenario} "
                        f"(applied across the {horizon}-day forecast horizon)."
                    )
                    for dv in selected_dims:
                        mask = baseline_future_panel[dim_for_scenario].astype(str) == str(dv)
                        base_val = float(baseline_future_panel.loc[mask, reg_col_model].mean())
                        col1, col2 = st.columns([3, 2])
                        with col1:
                            pct_change = st.slider(
                                f"{dim_for_scenario} = {dv} → % change in {reg_col_model}",
                                min_value=-100,
                                max_value=300,
                                value=0,
                                step=5,
                            )
                        with col2:
                            new_val = base_val * (1 + pct_change / 100.0)
                            st.write(f"Baseline per-day: **{base_val:,.0f}** → New per-day: **{new_val:,.0f}**")
                        dim_multipliers[dv] = 1 + pct_change / 100.0

                if st.button("Run What-If Scenario"):
                    if not dim_multipliers:
                        st.warning("Select at least one dimension value and set a % change.")
                    else:
                        with st.spinner("Recomputing forecast for scenario..."):
                            # Create scenario panel by applying multipliers on regressor
                            scenario_future_panel = baseline_future_panel.copy()
                            dim_str = scenario_future_panel[dim_for_scenario].astype(str)
                            for dv, mult in dim_multipliers.items():
                                mask = dim_str == str(dv)
                                scenario_future_panel.loc[mask, reg_col_model] *= mult

                            # Predict with model
                            scenario_preds_panel = model.predict_for_panel(scenario_future_panel)
                            scenario_preds_panel[target_col] = scenario_preds_panel[target_col].clip(lower=0)
                            scenario_forecast = (
                                scenario_preds_panel[[date_col, target_col]]
                                .groupby(date_col, as_index=False)
                                .sum().round(0)
                            )
                            scenario_forecast = to_int_forecast(scenario_forecast, target_col)

                            scenario_forecast["type"] = "Scenario forecast"
                            scenario_forecast[target_col] = scenario_forecast[target_col].clip(lower=0)
                            baseline = baseline_forecast.assign(type="Baseline forecast")
                            combined_s1 = pd.concat(
                                [
                                    hist[[date_col, target_col, "type"]],
                                    baseline[[date_col, target_col, "type"]],
                                    scenario_forecast[[date_col, target_col, "type"]],
                                ]
                            )

                            # --- Line chart: history vs baseline vs scenario ---
                            fig_s1 = px.line(
                                combined_s1,
                                x=date_col,
                                y=target_col,
                                color="type",
                                title="History vs Baseline vs Scenario (What-If)",
                            )
                            st.plotly_chart(fig_s1, use_container_width=True)

                            # --- KPI cards: total target, total spend, CPA ---
                            base_target_sum = baseline_forecast[target_col].sum()
                            scen_target_sum = scenario_forecast[target_col].sum()
                            base_spend_sum = baseline_future_panel[reg_col_model].sum()
                            scen_spend_sum = scenario_future_panel[reg_col_model].sum()

                            # base_cpa = base_spend_sum / base_target_sum if base_target_sum > 0 else np.nan
                            # scen_cpa = scen_spend_sum / scen_target_sum if scen_target_sum > 0 else np.nan

                            col_s1, col_s2, col_s3 = st.columns(3)
                            with col_s1:
                                st.metric(
                                    "Forecast total target (baseline)",
                                    f"{base_target_sum:,.0f}",
                                )
                            with col_s2:
                                st.metric(
                                    "Forecast total target (scenario)",
                                    f"{scen_target_sum:,.0f}",
                                    delta=f"{scen_target_sum - base_target_sum:,.0f}",
                                )
                            # with col_s3:
                            #     st.metric(
                            #         f"CPA ({reg_col_model} / {target_col})",
                            #         f"{scen_cpa:,.2f}" if not np.isnan(scen_cpa) else "NA",
                            #         delta=(
                            #             f"{scen_cpa - base_cpa:,.2f}"
                            #             if not np.isnan(base_cpa) and not np.isnan(scen_cpa)
                            #             else None
                            #         ),
                            #     )

                            # --- Per-dimension table (baseline vs scenario) ---
                            # Aggregate baseline by dimension
                            base_dim = (
                                baseline_preds_panel[[dim_for_scenario, target_col]]
                                .groupby(dim_for_scenario, as_index=False)
                                .sum().round(0)
                                .rename(columns={target_col: "base_target"})
                            )
                            base_dim_reg = (
                                baseline_future_panel[[dim_for_scenario, reg_col_model]]
                                .groupby(dim_for_scenario, as_index=False)
                                .sum().round(0)
                                .rename(columns={reg_col_model: "base_reg"})
                            )
                            base_dim = base_dim.merge(base_dim_reg, on=dim_for_scenario, how="outer")

                            # Aggregate scenario by dimension
                            scen_dim = (
                                scenario_preds_panel[[dim_for_scenario, target_col]]
                                .groupby(dim_for_scenario, as_index=False)
                                .sum().round(0)
                                .rename(columns={target_col: "scen_target"})
                            )
                            scen_dim_reg = (
                                scenario_future_panel[[dim_for_scenario, reg_col_model]]
                                .groupby(dim_for_scenario, as_index=False)
                                .sum().round(0)
                                .rename(columns={reg_col_model: "scen_reg"})
                            )
                            scen_dim = scen_dim.merge(scen_dim_reg, on=dim_for_scenario, how="outer")

                            dim_compare = base_dim.merge(scen_dim, on=dim_for_scenario, how="outer")
                            # dim_compare["base_cpa"] = dim_compare["base_reg"] / dim_compare["base_target"].replace(0, np.nan)
                            # dim_compare["scen_cpa"] = dim_compare["scen_reg"] / dim_compare["scen_target"].replace(0, np.nan)
                            dim_compare["Δ_target"] = (dim_compare["scen_target"] - dim_compare["base_target"]).clip(lower=0)
                            dim_compare["Δ_reg"] = (dim_compare["scen_reg"] - dim_compare["base_reg"]).clip(lower=0)

                            st.write(f"**Per-{dim_for_scenario} comparison (baseline vs scenario):**")
                            st.dataframe(dim_compare)

                            # --- Natural language summary ---
                            changed_text = ", ".join(
                                [f"{dv} ({(mult - 1) * 100:+.0f}% {reg_col_model})"
                                 for dv, mult in dim_multipliers.items()]
                            )
                            uplift_pct = (
                                (scen_target_sum - base_target_sum) / base_target_sum * 100
                                if base_target_sum > 0
                                else np.nan
                            )
                            spend_delta_pct = (
                                (scen_spend_sum - base_spend_sum) / base_spend_sum * 100
                                if base_spend_sum > 0
                                else np.nan
                            )

                            st.markdown("**Scenario summary (business view):**")
                            summary_lines = [
                                f"- You changed spends for: **{changed_text}**.",
                                f"- Forecasted total **{target_col}** moves from **{base_target_sum:,.0f}** "
                                f"to **{scen_target_sum:,.0f}** "
                                f"({uplift_pct:+.1f}% vs baseline)." if not np.isnan(uplift_pct) else "",
                                f"- Total **{reg_col_model}** moves from **{base_spend_sum:,.0f}** "
                                f"to **{scen_spend_sum:,.0f}** "
                                f"({spend_delta_pct:+.1f}% vs baseline)." if not np.isnan(spend_delta_pct) else "",
                                # f"- CPA changes from **{base_cpa:,.2f}** to **{scen_cpa:,.2f}** "
                                # f"(lower is better)." if not np.isnan(base_cpa) and not np.isnan(scen_cpa) else "",
                            ]
                            for line in summary_lines:
                                if line:
                                    st.markdown(line)

        # ==================================================================================
    # 4️⃣ Reverse Target – desired target → required regressor change (with summary)
    # ==================================================================================
    elif section == "Reverse Target":
        if "baseline_future_panel" not in st.session_state:
            st.warning("Please train the model and generate forecast in 'Forecast & Performance' first.")
        else:
            st.subheader("Reverse: Desired target → required spends by dimension")

            df_panel = st.session_state["df_panel"]
            dim_cols_model = st.session_state["dim_cols_model"]
            reg_col_model = st.session_state["reg_col_model"]
            model: PanelRegressorMulti = st.session_state["model"]
            baseline_future_panel = st.session_state["baseline_future_panel"]
            baseline_preds_panel = st.session_state["baseline_preds_panel"]
            baseline_forecast = st.session_state["baseline_forecast"]

            hist = st.session_state["df_total"].copy()
            hist["type"] = "History"

            base_target_sum = baseline_forecast[target_col].sum()
            base_spend_sum = baseline_future_panel[reg_col_model].sum()
            # base_cpa = base_spend_sum / base_target_sum if base_target_sum > 0 else np.nan

            # User can input absolute target or percentage uplift
            col_rt1, col_rt2 = st.columns(2)
            with col_rt1:
                mode = st.radio(
                    "Target mode",
                    options=["Absolute target", "% uplift vs baseline"],
                    index=0,
                )
            if mode == "Absolute target":
                desired_total = st.number_input(
                    f"Desired total `{target_col}` over next {horizon} days",
                    min_value=0.0,
                    value=float(base_target_sum),
                    step=max(1.0, base_target_sum * 0.05) if base_target_sum > 0 else 1.0,
                )
            else:
                uplift_pct = st.number_input(
                    "Desired % uplift vs baseline forecast",
                    min_value=-100.0,
                    max_value=300.0,
                    value=10.0,
                    step=5.0,
                )
                desired_total = base_target_sum * (1 + uplift_pct / 100.0)

            if not dim_cols_model:
                st.error("Model was trained without dimensions. Please retrain with at least one dimension.")
            else:
                dim_for_scenario = st.selectbox(
                    "Select dimension column whose spends you are willing to change",
                    options=dim_cols_model,
                )

                dim_values = (
                    baseline_future_panel[dim_for_scenario]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
                dim_values = sorted(dim_values)

                dims_to_adjust = st.multiselect(
                    f"{dim_for_scenario} values whose `{reg_col_model}` you are willing to change",
                    options=dim_values,
                    default=dim_values,
                )

                st.caption(
                    f"Reverse calculation will scale `{reg_col_model}` for the selected {dim_for_scenario} values "
                    f"until the total `{target_col}` forecast is close to your desired target."
                )

                if st.button("Run Reverse Scenario"):
                    if not dims_to_adjust:
                        st.warning("Select at least one dimension value to adjust.")
                    else:
                        with st.spinner("Solving for required multiplier on spends..."):
                            best_mult, best_preds_panel = solve_for_target_sum_global_multiplier(
                                model=model,
                                base_future_panel=baseline_future_panel,
                                date_col=date_col,
                                dim_col=dim_for_scenario,
                                reg_col=reg_col_model,
                                target_col=target_col,
                                target_sum=desired_total,
                                dims_to_adjust=dims_to_adjust,
                            )
                            best_preds_panel[target_col] = best_preds_panel[target_col].clip(lower=0)

                            scenario2_forecast = (
                                best_preds_panel[[date_col, target_col]]
                                .groupby(date_col, as_index=False)
                                .sum().round(0)
                            )
                            scenario2_forecast = to_int_forecast(scenario2_forecast, target_col)
                            scenario2_forecast["type"] = "Reverse scenario forecast"

                            baseline = baseline_forecast.assign(type="Baseline forecast")
                            combined_s2 = pd.concat(
                                [
                                    hist[[date_col, target_col, "type"]],
                                    baseline[[date_col, target_col, "type"]],
                                    scenario2_forecast[[date_col, target_col, "type"]],
                                ]
                            )

                            # --- Line chart baseline vs reverse ---
                            fig_s2 = px.line(
                                combined_s2,
                                x=date_col,
                                y=target_col,
                                color="type",
                                title="Baseline vs Reverse Scenario (target → required spends)",
                            )
                            st.plotly_chart(fig_s2, use_container_width=True)

                            # --- KPI cards ---
                            scen_target_sum = scenario2_forecast[target_col].sum()
                            scen_spend_sum = best_preds_panel[reg_col_model].sum()
                            # scen_cpa = scen_spend_sum / scen_target_sum if scen_target_sum > 0 else np.nan

                            col_t1, col_t2, col_t3 = st.columns(3)
                            with col_t1:
                                st.metric("Baseline forecast total target", f"{base_target_sum:,.0f}")
                            with col_t2:
                                st.metric("Reverse scenario total target", f"{scen_target_sum:,.0f}")
                            # with col_t3:
                            #     st.metric(
                            #         "Baseline CPA",
                            #         f"{base_cpa:,.2f}" if not np.isnan(base_cpa) else "NA",
                            #     )

                            col_t4, col_t5, col_t6 = st.columns(3)
                            with col_t4:
                                st.metric(
                                    "Baseline total spends",
                                    f"{base_spend_sum:,.0f}",
                                )
                            with col_t5:
                                st.metric(
                                    "Required total spends",
                                    f"{scen_spend_sum:,.0f}",
                                    delta=f"{scen_spend_sum - base_spend_sum:,.0f}",
                                )
                            # with col_t6:
                            #     st.metric(
                            #         "Reverse scenario CPA",
                            #         f"{scen_cpa:,.2f}" if not np.isnan(scen_cpa) else "NA",
                            #         delta=(
                            #             f"{scen_cpa - base_cpa:,.2f}"
                            #             if not np.isnan(base_cpa) and not np.isnan(scen_cpa)
                            #             else None
                            #         ),
                            #     )

                            # --- Per-dimension regressor summary before vs after ---
                            base_tot_reg = (
                                baseline_future_panel.groupby(dim_for_scenario)[reg_col_model].sum().round(0)
                            )
                            req_tot_reg = (
                                best_preds_panel.groupby(dim_for_scenario)[reg_col_model].sum().round(0)
                            )

                            summary = pd.DataFrame({
                                dim_for_scenario: base_tot_reg.index,
                                "baseline_reg_sum": base_tot_reg.values,
                                "required_reg_sum": req_tot_reg.reindex(base_tot_reg.index).values,
                            })
                            summary["delta_reg"] = summary["required_reg_sum"] - summary["baseline_reg_sum"]

                            st.write(f"**Baseline vs required total `{reg_col_model}` by {dim_for_scenario}:**")
                            st.dataframe(summary)

                            # --- Natural language summary ---
                            target_diff_pct = (
                                (scen_target_sum - base_target_sum) / base_target_sum * 100
                                if base_target_sum > 0
                                else np.nan
                            )
                            spend_diff_pct = (
                                (scen_spend_sum - base_spend_sum) / base_spend_sum * 100
                                if base_spend_sum > 0
                                else np.nan
                            )

                            adjusted_str = ", ".join(dims_to_adjust)
                            st.markdown("**Reverse scenario summary (business view):**")
                            lines = [
                                f"- You want total **{target_col} ≈ {desired_total:,.0f}** over next {horizon} days.",
                                f"- Solver suggests multiplying `{reg_col_model}` by **{best_mult:.2f}x** "
                                f"for selected {dim_for_scenario} values: **{adjusted_str}**.",
                                f"- Forecasted `{target_col}` goes from **{base_target_sum:}** "
                                f"to **{scen_target_sum:,.0f}** "
                                f"({target_diff_pct:+.1f}% vs baseline)." if not np.isnan(target_diff_pct) else "",
                                f"- Total `{reg_col_model}` goes from **{base_spend_sum:}** "
                                f"to **{scen_spend_sum:,.0f}** "
                                f"({spend_diff_pct:+.1f}% vs baseline)." if not np.isnan(spend_diff_pct) else "",
                                # f"- CPA changes from **{base_cpa:,.2f}** to **{scen_cpa:,.2f}** "
                                # f"(lower is better)." if not np.isnan(base_cpa) and not np.isnan(scen_cpa) else "",
                            ]
                            for line in lines:
                                if line:
                                    st.markdown(line)
