"""
dashboard.py
------------
Phase 9: Deployment

Interactive Plotly Dash inventory dashboard that displays:
  - Trend forecast chart per silhouette
  - Cluster heatmap (winning feature combinations)
  - KPI scorecard panel
  - Inventory lifecycle classification table (Stable vs. High-Volatility)

Run with:
    python -m src.visualization.dashboard
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


# ── Chart helpers (usable from notebooks) ─────────────────────────────────────

def plot_forecast(
    historical: pd.DataFrame,
    forecast: pd.DataFrame,
    silhouette: str,
    date_col: str = "ds",
    value_col: str = "y",
    yhat_col: str = "yhat",
) -> go.Figure:
    """Line chart of historical interest + Prophet forecast with confidence band."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=historical[date_col],
            y=historical[value_col],
            name="Historical",
            line=dict(color="#1f77b4"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast[date_col],
            y=forecast[yhat_col],
            name="Forecast",
            line=dict(color="#ff7f0e", dash="dash"),
        )
    )
    if "yhat_upper" in forecast.columns and "yhat_lower" in forecast.columns:
        fig.add_trace(
            go.Scatter(
                x=pd.concat([forecast[date_col], forecast[date_col][::-1]]),
                y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"][::-1]]),
                fill="toself",
                fillcolor="rgba(255,127,14,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Confidence interval",
            )
        )
    fig.update_layout(
        title=f"Trend Forecast — {silhouette}",
        xaxis_title="Week",
        yaxis_title="Search Interest (0–100)",
        template="plotly_white",
        legend=dict(orientation="h"),
    )
    return fig


def plot_cluster_heatmap(profile: pd.DataFrame) -> go.Figure:
    """Heatmap of normalised feature means per cluster."""
    normed = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
    fig = px.imshow(
        normed.T,
        aspect="auto",
        color_continuous_scale="RdYlGn",
        title="Cluster Feature Profiles (normalised)",
        labels=dict(x="Cluster", y="Feature", color="Norm. Value"),
    )
    return fig


def plot_elbow(k_range: range, inertias: list[float]) -> go.Figure:
    """Elbow chart for K-Means inertia vs. number of clusters."""
    fig = go.Figure(
        go.Scatter(
            x=list(k_range),
            y=inertias,
            mode="lines+markers",
            marker=dict(size=8),
            line=dict(color="#2ca02c"),
        )
    )
    fig.update_layout(
        title="K-Means Elbow Method",
        xaxis_title="Number of clusters (k)",
        yaxis_title="Inertia",
        template="plotly_white",
    )
    return fig


def plot_silhouette_scores(k_range: range, scores: list[float]) -> go.Figure:
    """Bar chart of average silhouette scores per k."""
    fig = px.bar(
        x=list(k_range),
        y=scores,
        labels={"x": "Number of clusters (k)", "y": "Silhouette Score"},
        title="Silhouette Scores per k",
        template="plotly_white",
        color=scores,
        color_continuous_scale="Blues",
    )
    return fig


def plot_kpi_scorecard(kpi_df: pd.DataFrame) -> go.Figure:
    """Table figure showing KPI results with colour-coded status."""
    colors = [
        ["#d4edda" if s == "PASS" else "#f8d7da" for s in kpi_df["Status"]]
    ] * len(kpi_df.columns)
    fig = go.Figure(
        go.Table(
            header=dict(
                values=list(kpi_df.columns),
                fill_color="#343a40",
                font=dict(color="white", size=13),
                align="left",
            ),
            cells=dict(
                values=[kpi_df[c] for c in kpi_df.columns],
                fill_color=[
                    ["white"] * len(kpi_df),
                    ["white"] * len(kpi_df),
                    ["white"] * len(kpi_df),
                    ["#d4edda" if s == "PASS" else "#f8d7da" for s in kpi_df["Status"]],
                ],
                align="left",
                font=dict(size=12),
            ),
        )
    )
    fig.update_layout(title="Business KPI Scorecard", template="plotly_white")
    return fig


# ── Dash application ──────────────────────────────────────────────────────────

def create_app(
    forecast_data: dict[str, tuple[pd.DataFrame, pd.DataFrame]] | None = None,
    cluster_profile: pd.DataFrame | None = None,
    kpi_df: pd.DataFrame | None = None,
):
    """Build and return a Dash application instance.

    Parameters
    ----------
    forecast_data:
        Dict mapping silhouette name → (historical_df, forecast_df).
    cluster_profile:
        Output of ``FootwearClusterer.cluster_profile()``.
    kpi_df:
        Output of ``evaluation.kpi_report()``.
    """
    try:
        import dash
        from dash import dcc, html, Input, Output
    except ImportError as e:
        raise ImportError("Install dash: pip install dash") from e

    app = dash.Dash(__name__, title="Women's Footwear Trend Dashboard")

    silhouette_options = list(forecast_data.keys()) if forecast_data else []

    app.layout = html.Div(
        style={"fontFamily": "Arial, sans-serif", "padding": "20px"},
        children=[
            html.H1("Predictive Analysis of Trends — Women's Footwear"),
            html.Hr(),

            # ── KPI Scorecard ──────────────────────────────────────────────
            html.H2("Business KPIs"),
            dcc.Graph(
                id="kpi-scorecard",
                figure=plot_kpi_scorecard(kpi_df) if kpi_df is not None else go.Figure(),
            ),

            # ── Trend Forecast ────────────────────────────────────────────
            html.H2("Trend Forecast by Silhouette"),
            dcc.Dropdown(
                id="silhouette-selector",
                options=[{"label": s, "value": s} for s in silhouette_options],
                value=silhouette_options[0] if silhouette_options else None,
                clearable=False,
                style={"width": "400px"},
            ),
            dcc.Graph(id="forecast-chart"),

            # ── Cluster Heatmap ───────────────────────────────────────────
            html.H2("Cluster Feature Profiles"),
            dcc.Graph(
                id="cluster-heatmap",
                figure=(
                    plot_cluster_heatmap(cluster_profile)
                    if cluster_profile is not None
                    else go.Figure()
                ),
            ),
        ],
    )

    @app.callback(
        Output("forecast-chart", "figure"),
        Input("silhouette-selector", "value"),
    )
    def update_forecast(silhouette):
        if not silhouette or forecast_data is None or silhouette not in forecast_data:
            return go.Figure()
        historical, forecast = forecast_data[silhouette]
        return plot_forecast(historical, forecast, silhouette)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=8050)
