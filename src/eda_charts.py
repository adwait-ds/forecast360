import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.seasonal import seasonal_decompose
from plotly.subplots import make_subplots


def plot_overall_trend(df: pd.DataFrame, date_col :str, target_col: str):
    df[date_col] = pd.to_datetime(df[date_col],format='%d-%m-%Y')
    fig = px.line(df, x=date_col, y=target_col, title="Overall Trend")
    return fig


def plot_mom_wow(df: pd.DataFrame, date_col: str, target_col: str):
    df = df.copy()
    df["month"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    df["week"] = df[date_col].dt.to_period("W").dt.start_time

    mom = df.groupby("month", as_index=False)[target_col].sum()
    mom["pct_change"] = mom[target_col].pct_change() * 100

    wow = df.groupby("week", as_index=False)[target_col].sum()
    wow["pct_change"] = wow[target_col].pct_change() * 100

    fig_mom = go.Figure()
    fig_mom.add_trace(go.Bar(x=mom["month"], y=mom[target_col], name="Monthly Total"))
    fig_mom.add_trace(go.Scatter(
        x=mom["month"],
        y=mom["pct_change"],
        name="% Change",
        yaxis="y2",
        mode="lines+markers"
    ))
    fig_mom.update_layout(
        title="Month-on-Month (Total & % Change)",
        yaxis=dict(title=target_col),
        yaxis2=dict(
            title="% Change",
            overlaying="y",
            side="right"
        )
    )

    fig_wow = go.Figure()
    fig_wow.add_trace(go.Bar(x=wow["week"], y=wow[target_col], name="Weekly Total"))
    fig_wow.add_trace(go.Scatter(
        x=wow["week"],
        y=wow["pct_change"],
        name="% Change",
        yaxis="y2",
        mode="lines+markers"
    ))
    fig_wow.update_layout(
        title="Week-on-Week (Total & % Change)",
        yaxis=dict(title=target_col),
        yaxis2=dict(
            title="% Change",
            overlaying="y",
            side="right"
        )
    )

    return fig_mom, fig_wow


def plot_dow_seasonality(df: pd.DataFrame, date_col: str, target_col: str):
    df = df.copy()
    df["day_of_week"] = df[date_col].dt.day_name()
    dow = df.groupby("day_of_week", as_index=False)[target_col].mean()
    # order by weekday
    dow["idx"] = pd.Categorical(
        dow["day_of_week"],
        categories=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        ordered=True
    )
    dow = dow.sort_values("idx")
    fig = px.bar(dow, x="day_of_week", y=target_col, title="Day-of-Week Seasonality (Average)", text=target_col)
    fig.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    fig.update_layout(yaxis=dict(title=target_col))
    return fig


def plot_decomposition(df: pd.DataFrame, date_col: str, target_col: str, period: int = 7):
    df = df.copy()
    df = df.set_index(date_col)
    if df[target_col].notna().sum() < period * 2:
        return None  # not enough data

    result = seasonal_decompose(df[target_col], model="additive", period=period, extrapolate_trend="freq")

    fig = make_decomposition_figure(result, df.index)
    return fig


def make_decomposition_figure(result, index):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        subplot_titles=("Observed", "Trend", "Seasonal", "Residual"))

    fig.add_trace(go.Scatter(x=index, y=result.observed, name="Observed"), row=1, col=1)
    fig.add_trace(go.Scatter(x=index, y=result.trend, name="Trend"), row=2, col=1)
    fig.add_trace(go.Scatter(x=index, y=result.seasonal, name="Seasonal"), row=3, col=1)
    fig.add_trace(go.Scatter(x=index, y=result.resid, name="Residual"), row=4, col=1)

    fig.update_layout(height=800, title_text="Seasonal Decomposition")
    return fig
