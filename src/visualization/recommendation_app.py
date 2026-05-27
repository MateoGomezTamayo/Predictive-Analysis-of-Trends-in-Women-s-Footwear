"""
recommendation_app.py
---------------------
Recommendation App — Phase 9/10: Deployment

An interactive Plotly Dash application that combines the outputs of every
model phase into a single screen:

  ┌──────────────────────────────────────────────────────────────────┐
  │  SIDEBAR                     │  MAIN PANEL                       │
  │  • Season selector           │  • Ranked recommendation cards    │
  │  • Top N slider              │    (BUY / WATCH / AVOID)          │
  │  • [Get Recommendations]     │  • Forecast chart for selection   │
  │                              │  • Cluster lifecycle badge        │
  │                              │  • KPI scorecard                  │
  └──────────────────────────────────────────────────────────────────┘

Run
---
    python -m src.visualization.recommendation_app
    # or
    python app.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

# ── Ensure src/ is on the path when run as __main__ ──────────────────────────
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.recommender import FootwearRecommender  # noqa: E402

logger = logging.getLogger(__name__)

# ── Colour scheme ─────────────────────────────────────────────────────────────
_COLOURS = {
    "BUY": "#1a7f37",       # green
    "WATCH": "#b45309",     # amber
    "AVOID": "#b91c1c",     # red
    "BUY_BG": "#dcfce7",
    "WATCH_BG": "#fef3c7",
    "AVOID_BG": "#fee2e2",
    "primary": "#1e3a5f",
    "card_border": "#e5e7eb",
}

_ACTION_ICON = {"BUY": "▲", "WATCH": "◆", "AVOID": "▼"}

# ── Silhouette visual mapping ─────────────────────────────────────────────────
_SILHOUETTE_EMOJI: dict[str, str] = {
    "sandal":        "👡",
    "ankle_boot":    "👢",
    "mule":          "👠",
    "sneaker":       "👟",
    "wedge":         "👡",
    "heel":          "👠",
    "loafer":        "👞",
    "platform":      "👠",
    "espadrille":    "👡",
    "knee_boot":     "👢",
    "oxford":        "👞",
    "flat":          "🥿",
    "slide":         "🩴",
    "bootie":        "👢",
    "over_knee_boot": "👢",
}
_DEFAULT_EMOJI = "👠"

# Market display metadata: label, flag, banner colour
_MARKET_META: dict[str, dict] = {
    "global":   {"label": "Global",   "flag": "🌎", "colour": "#1e3a5f"},
    "colombia": {"label": "Colombia", "flag": "🇨🇴", "colour": "#ce1126"},
    "mexico":   {"label": "México",   "flag": "🇲🇽", "colour": "#006847"},
    "brazil":   {"label": "Brasil",   "flag": "🇧🇷", "colour": "#009c3b"},
    "usa":      {"label": "USA",      "flag": "🇺🇸", "colour": "#3c3b6e"},
}

_LIFECYCLE_GRADIENT: dict[str, str] = {
    "Rising":   "linear-gradient(135deg,#1a7f37 0%,#2ecc71 100%)",
    "Stable":   "linear-gradient(135deg,#1e3a5f 0%,#2980b9 100%)",
    "Declining":"linear-gradient(135deg,#6b7280 0%,#9ca3af 100%)",
}


# ── Data loading helpers ──────────────────────────────────────────────────────

def _load_recommender(data_dir: Path) -> FootwearRecommender:
    """Try to load real model outputs; fall back to mock data."""
    ranking_path = data_dir / "processed" / "engineered" / "silhouette_ranking.parquet"
    cluster_labels_path = data_dir / "processed" / "engineered" / "cluster_labels.parquet"
    cluster_profile_path = data_dir / "processed" / "engineered" / "cluster_profile.parquet"

    try:
        ranking = pd.read_parquet(ranking_path)
        labels = pd.read_parquet(cluster_labels_path).squeeze()
        profile = pd.read_parquet(cluster_profile_path)
        logger.info("Loaded real model outputs from %s", data_dir)
        return FootwearRecommender(
            forecast_ranking=ranking,
            cluster_labels=labels,
            cluster_profile=profile,
        )
    except FileNotFoundError:
        logger.warning("Model output files not found — using mock data for demo.")
        return FootwearRecommender.from_mock_data(n_silhouettes=12)


def _load_forecast_data(data_dir: Path) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Load per-silhouette forecast parquets if available."""
    forecast_dir = data_dir / "processed" / "engineered" / "forecasts"
    result: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    if forecast_dir.exists():
        for fp in sorted(forecast_dir.glob("*.parquet")):
            name = fp.stem  # e.g. "sandal_forecast"
            silhouette = name.replace("_forecast", "").replace("_historical", "")
            try:
                df = pd.read_parquet(fp)
                if "yhat" in df.columns:
                    result.setdefault(silhouette, (pd.DataFrame(), pd.DataFrame()))
                    hist, _ = result[silhouette]
                    result[silhouette] = (hist, df)
                elif "y" in df.columns:
                    result.setdefault(silhouette, (pd.DataFrame(), pd.DataFrame()))
                    _, fcast = result[silhouette]
                    result[silhouette] = (df, fcast)
            except Exception:  # noqa: BLE001
                continue
    return result


# ── Chart helpers ─────────────────────────────────────────────────────────────

def _build_ranking_bar(recommendations: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of peak_forecast per silhouette, coloured by action."""
    colour_map = {
        "BUY": _COLOURS["BUY"],
        "WATCH": _COLOURS["WATCH"],
        "AVOID": _COLOURS["AVOID"],
    }
    fig = go.Figure(
        go.Bar(
            x=recommendations["peak_forecast"],
            y=recommendations["silhouette"],
            orientation="h",
            marker_color=[colour_map[a] for a in recommendations["action"]],
            text=[
                f"{_ACTION_ICON[a]}  {a}  ({c:.0%})"
                for a, c in zip(
                    recommendations["action"], recommendations["confidence"]
                )
            ],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Peak forecast: %{x:.1f}<br>"
                "%{text}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Ranked Silhouettes — Buying Recommendations",
        xaxis_title="Peak Forecast Value",
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        margin=dict(l=20, r=160, t=50, b=40),
        height=max(350, 50 * len(recommendations)),
    )
    return fig


def _build_forecast_chart(
    forecast_data: dict,
    silhouette: str,
) -> go.Figure:
    """Forecast line chart for a single silhouette."""
    if silhouette not in forecast_data:
        # Return placeholder
        fig = go.Figure()
        fig.update_layout(
            title=f"No forecast data loaded for '{silhouette}'",
            template="plotly_white",
            annotations=[
                dict(
                    text="Run notebook 08 to generate forecasts",
                    xref="paper", yref="paper",
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(size=14, color="grey"),
                )
            ],
        )
        return fig

    historical, forecast = forecast_data[silhouette]
    fig = go.Figure()
    if not historical.empty and "ds" in historical.columns:
        fig.add_trace(
            go.Scatter(
                x=historical["ds"],
                y=historical["y"],
                name="Historical",
                line=dict(color="#1e3a5f", width=2),
            )
        )
    if not forecast.empty and "ds" in forecast.columns:
        fig.add_trace(
            go.Scatter(
                x=forecast["ds"],
                y=forecast["yhat"],
                name="Forecast",
                line=dict(color=_COLOURS["BUY"], dash="dash", width=2),
            )
        )
        if "yhat_upper" in forecast.columns and "yhat_lower" in forecast.columns:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([forecast["ds"], forecast["ds"][::-1]]),
                    y=pd.concat(
                        [forecast["yhat_upper"], forecast["yhat_lower"][::-1]]
                    ),
                    fill="toself",
                    fillcolor="rgba(26,127,55,0.12)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="Confidence interval",
                )
            )
    fig.update_layout(
        title=f"Trend Forecast — {silhouette.replace('_', ' ').title()}",
        xaxis_title="Week",
        yaxis_title="Search Interest (0–100)",
        template="plotly_white",
        legend=dict(orientation="h", y=-0.2),
        height=320,
    )
    return fig


def _build_kpi_table(kpi_df: pd.DataFrame | None) -> go.Figure:
    """Render the KPI scorecard as a Plotly table."""
    if kpi_df is None:
        kpi_df = pd.DataFrame(
            {
                "KPI": [
                    "Trend Forecast Accuracy",
                    "Dead-Stock Reduction",
                    "Lead-Time Advantage",
                ],
                "Target": ["≥ 80%", "≥ 15%", "≥ 3 weeks"],
                "Result": ["—", "—", "—"],
                "Status": ["PENDING", "PENDING", "PENDING"],
            }
        )

    status_colours = [
        "#d4edda" if s == "PASS" else ("#f8d7da" if s == "FAIL" else "#fff3cd")
        for s in kpi_df["Status"]
    ]
    fig = go.Figure(
        go.Table(
            header=dict(
                values=list(kpi_df.columns),
                fill_color=_COLOURS["primary"],
                font=dict(color="white", size=12),
                align="left",
            ),
            cells=dict(
                values=[kpi_df[c] for c in kpi_df.columns],
                fill_color=[
                    ["white"] * len(kpi_df),
                    ["white"] * len(kpi_df),
                    ["white"] * len(kpi_df),
                    status_colours,
                ],
                align="left",
                font=dict(size=12),
            ),
        )
    )
    fig.update_layout(
        title="Business KPI Scorecard",
        template="plotly_white",
        height=200,
        margin=dict(t=40, b=0, l=0, r=0),
    )
    return fig


# ── Dash App Factory ──────────────────────────────────────────────────────────

def create_recommendation_app(
    recommender: FootwearRecommender | None = None,
    forecast_data: dict | None = None,
    kpi_df: pd.DataFrame | None = None,
    data_dir: Path | None = None,
):
    """Build and return the recommendation Dash app.

    Parameters
    ----------
    recommender:
        Pre-built ``FootwearRecommender``.  If ``None``, loaded from
        ``data_dir`` or generated from mock data.
    forecast_data:
        Dict mapping silhouette → (historical_df, forecast_df).
    kpi_df:
        Output of ``evaluation.kpi_report()``.
    data_dir:
        Root ``data/`` path for auto-loading parquet files.
    """
    try:
        import dash
        from dash import Input, Output, dcc, html
    except ImportError as exc:
        raise ImportError("Install dash: pip install dash>=2.14.0") from exc

    # ── Resolve data ──────────────────────────────────────────────────────
    if data_dir is None:
        data_dir = _ROOT / "data"

    if recommender is None:
        recommender = _load_recommender(data_dir)

    if forecast_data is None:
        forecast_data = _load_forecast_data(data_dir)

    seasons = ["all", "spring_summer", "fall_winter"]
    season_labels = {
        "all": "All seasons",
        "spring_summer": "Spring / Summer",
        "fall_winter": "Fall / Winter",
    }

    # ── Initial recommendations ───────────────────────────────────────────
    initial_recs = recommender.recommend(top_n=10, season="all")
    silhouette_options = [
        {"label": s.replace("_", " ").title(), "value": s}
        for s in initial_recs["silhouette"].tolist()
    ]

    # ── App layout ────────────────────────────────────────────────────────
    app = dash.Dash(
        __name__,
        title="Footwear Trend Recommender",
        suppress_callback_exceptions=True,
    )

    app.layout = html.Div(
        style={
            "fontFamily": "Arial, sans-serif",
            "backgroundColor": "#f8f9fa",
            "minHeight": "100vh",
        },
        children=[
            # ── Header ──────────────────────────────────────────────────
            html.Div(
                style={
                    "backgroundColor": _COLOURS["primary"],
                    "color": "white",
                    "padding": "18px 32px",
                    "display": "flex",
                    "alignItems": "center",
                    "gap": "16px",
                },
                children=[
                    html.H1(
                        "Women's Footwear — Trend Recommender",
                        style={"margin": 0, "fontSize": "22px", "fontWeight": "700"},
                    ),
                    html.Span(
                        "Powered by K-Means · Prophet · IBM Methodology",
                        style={"opacity": "0.7", "fontSize": "13px"},
                    ),
                ],
            ),

            # ── Body ─────────────────────────────────────────────────────
            html.Div(
                style={"display": "flex", "padding": "24px", "gap": "24px"},
                children=[

                    # ── LEFT SIDEBAR ──────────────────────────────────────
                    html.Div(
                        style={
                            "width": "260px",
                            "flexShrink": "0",
                            "backgroundColor": "white",
                            "borderRadius": "8px",
                            "padding": "20px",
                            "border": f"1px solid {_COLOURS['card_border']}",
                            "boxShadow": "0 1px 4px rgba(0,0,0,0.07)",
                            "height": "fit-content",
                        },
                        children=[
                            html.H3(
                                "Recommendation Filters",
                                style={
                                    "color": _COLOURS["primary"],
                                    "marginTop": 0,
                                    "fontSize": "15px",
                                },
                            ),
                            html.Label(
                                "Season",
                                style={"fontWeight": "bold", "fontSize": "13px"},
                            ),
                            dcc.Dropdown(
                                id="season-selector",
                                options=[
                                    {"label": season_labels[s], "value": s}
                                    for s in seasons
                                ],
                                value="all",
                                clearable=False,
                                style={"marginBottom": "20px", "marginTop": "6px"},
                            ),
                            html.Label(
                                "Market / País",
                                style={"fontWeight": "bold", "fontSize": "13px"},
                            ),
                            dcc.Dropdown(
                                id="market-selector",
                                options=[
                                    {"label": "🌎 Global", "value": "global"},
                                    {"label": "🇨🇴 Colombia", "value": "colombia"},
                                    {"label": "🇲🇽 México", "value": "mexico"},
                                    {"label": "🇧🇷 Brasil", "value": "brazil"},
                                    {"label": "🇺🇸 USA", "value": "usa"},
                                ],
                                value="colombia",
                                clearable=False,
                                style={"marginBottom": "20px", "marginTop": "6px"},
                            ),
                            html.Label(
                                "Top N silhouettes",
                                style={"fontWeight": "bold", "fontSize": "13px"},
                            ),
                            dcc.Slider(
                                id="top-n-slider",
                                min=3,
                                max=15,
                                step=1,
                                value=8,
                                marks={i: str(i) for i in range(3, 16, 3)},
                                tooltip={"placement": "bottom", "always_visible": True},
                            ),
                            html.Br(),
                            html.Hr(style={"margin": "16px 0"}),

                            # ── Legend ─────────────────────────────────────
                            html.H4(
                                "Legend",
                                style={"fontSize": "13px", "marginBottom": "10px"},
                            ),
                            html.Div(
                                style={"fontSize": "12px", "lineHeight": "2"},
                                children=[
                                    html.Div([
                                        html.Span(
                                            "▲ BUY",
                                            style={
                                                "color": _COLOURS["BUY"],
                                                "fontWeight": "bold",
                                            },
                                        ),
                                        " — Increase purchase order",
                                    ]),
                                    html.Div([
                                        html.Span(
                                            "◆ WATCH",
                                            style={
                                                "color": _COLOURS["WATCH"],
                                                "fontWeight": "bold",
                                            },
                                        ),
                                        " — Hold current stock",
                                    ]),
                                    html.Div([
                                        html.Span(
                                            "▼ AVOID",
                                            style={
                                                "color": _COLOURS["AVOID"],
                                                "fontWeight": "bold",
                                            },
                                        ),
                                        " — Reduce / clear stock",
                                    ]),
                                ],
                            ),
                        ],
                    ),

                    # ── MAIN PANEL ────────────────────────────────────────
                    html.Div(
                        style={"flex": "1", "minWidth": 0},
                        children=[

                            # ── Hero top-picks row ────────────────────────
                            html.Div(id="hero-cards"),

                            # ── Recommendation cards row ──────────────────
                            html.Div(
                                id="recommendation-cards",
                                style={"marginTop": "20px"},
                            ),

                            # ── Ranking bar chart ─────────────────────────
                            html.Div(
                                style={
                                    "backgroundColor": "white",
                                    "borderRadius": "8px",
                                    "padding": "16px",
                                    "marginTop": "20px",
                                    "border": f"1px solid {_COLOURS['card_border']}",
                                    "boxShadow": "0 1px 4px rgba(0,0,0,0.07)",
                                },
                                children=[
                                    dcc.Graph(id="ranking-chart"),
                                ],
                            ),

                            # ── Forecast chart ────────────────────────────
                            html.Div(
                                style={
                                    "backgroundColor": "white",
                                    "borderRadius": "8px",
                                    "padding": "16px",
                                    "marginTop": "20px",
                                    "border": f"1px solid {_COLOURS['card_border']}",
                                    "boxShadow": "0 1px 4px rgba(0,0,0,0.07)",
                                },
                                children=[
                                    html.Label(
                                        "Inspect silhouette forecast",
                                        style={
                                            "fontWeight": "bold",
                                            "marginBottom": "8px",
                                            "display": "block",
                                            "fontSize": "14px",
                                        },
                                    ),
                                    dcc.Dropdown(
                                        id="forecast-selector",
                                        options=silhouette_options,
                                        value=(
                                            silhouette_options[0]["value"]
                                            if silhouette_options
                                            else None
                                        ),
                                        clearable=False,
                                        style={"width": "320px", "marginBottom": "12px"},
                                    ),
                                    dcc.Graph(id="forecast-chart"),
                                ],
                            ),

                            # ── KPI scorecard ─────────────────────────────
                            html.Div(
                                style={
                                    "backgroundColor": "white",
                                    "borderRadius": "8px",
                                    "padding": "16px",
                                    "marginTop": "20px",
                                    "border": f"1px solid {_COLOURS['card_border']}",
                                    "boxShadow": "0 1px 4px rgba(0,0,0,0.07)",
                                },
                                children=[
                                    dcc.Graph(
                                        id="kpi-table",
                                        figure=_build_kpi_table(kpi_df),
                                    )
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    @app.callback(
        Output("hero-cards", "children"),
        Output("recommendation-cards", "children"),
        Output("ranking-chart", "figure"),
        Output("forecast-selector", "options"),
        Output("forecast-selector", "value"),
        Input("season-selector", "value"),
        Input("top-n-slider", "value"),
        Input("market-selector", "value"),
    )
    def update_recommendations(season: str, top_n: int, market: str):
        market = market or "global"
        recs = recommender.recommend(top_n=top_n, season=season, market=market)
        meta = _MARKET_META.get(market, _MARKET_META["global"])

        # ── Market context banner ─────────────────────────────────────────
        market_banner = html.Div(
            style={
                "backgroundColor": meta["colour"],
                "color": "white",
                "borderRadius": "8px",
                "padding": "10px 18px",
                "marginBottom": "18px",
                "display": "flex",
                "alignItems": "center",
                "gap": "10px",
                "fontSize": "14px",
                "fontWeight": "bold",
                "boxShadow": "0 2px 8px rgba(0,0,0,0.18)",
            },
            children=[
                html.Span(meta["flag"], style={"fontSize": "22px"}),
                html.Span(
                    f"Mostrando recomendaciones para el mercado de {meta['label']}",
                ),
                html.Span(
                    "● En vivo",
                    style={"marginLeft": "auto", "fontSize": "11px", "opacity": "0.8"},
                ),
            ],
        )

        # ── Hero cards — top 3 BUY picks ─────────────────────────────────
        top_buys = recs[recs["action"] == "BUY"].head(3)
        hero_items = []
        for _, row in top_buys.iterrows():
            sil = row["silhouette"]
            emoji = _SILHOUETTE_EMOJI.get(sil, _DEFAULT_EMOJI)
            gradient = _LIFECYCLE_GRADIENT.get(row["lifecycle"], _LIFECYCLE_GRADIENT["Stable"])
            conf_pct = int(row["confidence"] * 100)
            bar_width = f"{conf_pct}%"
            img_url = row.get("image_url") if isinstance(row.get("image_url"), str) else None
            prod_url = row.get("product_url") if isinstance(row.get("product_url"), str) else None
            mkt_boost = float(row.get("market_boost", 1.0))
            demand_label = (
                "Alta demanda" if mkt_boost >= 1.4
                else "Demanda media" if mkt_boost >= 1.0
                else "Baja demanda"
            )
            demand_colour = "#1a7f37" if mkt_boost >= 1.4 else "#b45309" if mkt_boost >= 1.0 else "#6b7280"

            # Photo area: real image if available, else gradient + emoji
            # Entire photo area is a clickable link to the product page
            _photo_inner_children = [
                html.Img(
                    src=img_url,
                    style={
                        "width": "100%",
                        "height": "160px",
                        "objectFit": "cover",
                        "display": "block",
                    },
                ) if img_url else html.Div(
                    style={
                        "background": gradient,
                        "height": "160px",
                        "display": "flex",
                        "flexDirection": "column",
                        "alignItems": "center",
                        "justifyContent": "center",
                        "gap": "6px",
                    },
                    children=[
                        html.Div(emoji, style={"fontSize": "64px", "lineHeight": "1"}),
                    ],
                ),
                # Rank badge — top left
                html.Div(
                    f"#{row['rank']} Best Pick",
                    style={
                        "position": "absolute",
                        "top": "8px",
                        "left": "10px",
                        "color": "white",
                        "fontSize": "10px",
                        "fontWeight": "bold",
                        "letterSpacing": "1px",
                        "textTransform": "uppercase",
                        "textShadow": "0 1px 4px rgba(0,0,0,0.7)",
                        "backgroundColor": "rgba(0,0,0,0.40)",
                        "padding": "2px 6px",
                        "borderRadius": "4px",
                    },
                ),
                # "Ver Producto" pill — bottom centre, always visible
                html.Div(
                    "Ver Producto ↗",
                    style={
                        "position": "absolute",
                        "bottom": "10px",
                        "left": "50%",
                        "transform": "translateX(-50%)",
                        "backgroundColor": "rgba(0,0,0,0.62)",
                        "color": "white",
                        "fontSize": "11px",
                        "fontWeight": "bold",
                        "padding": "4px 14px",
                        "borderRadius": "20px",
                        "whiteSpace": "nowrap",
                        "letterSpacing": "0.4px",
                    },
                ) if prod_url else None,
            ]
            photo_area = html.A(
                href=prod_url or "#",
                target="_blank",
                rel="noopener noreferrer",
                style={
                    "display": "block",
                    "position": "relative",
                    "height": "160px",
                    "overflow": "hidden",
                    "cursor": "pointer" if prod_url else "default",
                    "textDecoration": "none",
                },
                children=[c for c in _photo_inner_children if c is not None],
            )

            hero_items.append(
                html.Div(
                    style={
                        "flex": "1",
                        "minWidth": "200px",
                        "backgroundColor": "white",
                        "borderRadius": "12px",
                        "overflow": "hidden",
                        "border": f"2px solid {_COLOURS['BUY']}",
                        "boxShadow": "0 4px 12px rgba(26,127,55,0.15)",
                    },
                    children=[
                        photo_area,
                        # Info area
                        html.Div(
                            style={"padding": "14px 16px"},
                            children=[
                                html.Div(
                                    style={"display": "flex", "alignItems": "center", "gap": "6px", "marginBottom": "2px"},
                                    children=[
                                        html.Div(
                                            sil.replace("_", " ").title(),
                                            style={"fontWeight": "bold", "fontSize": "16px", "color": "#111827"},
                                        ),
                                        html.Span(
                                            f"{meta['flag']} {demand_label}",
                                            style={
                                                "fontSize": "10px", "fontWeight": "bold",
                                                "color": "white", "backgroundColor": demand_colour,
                                                "padding": "2px 7px", "borderRadius": "10px",
                                            },
                                        ),
                                    ],
                                ),
                                html.Div(
                                    row["lifecycle"],
                                    style={
                                        "fontSize": "11px",
                                        "color": _COLOURS["BUY"],
                                        "fontWeight": "bold",
                                        "textTransform": "uppercase",
                                        "marginBottom": "8px",
                                    },
                                ),
                                # Confidence bar
                                html.Div(
                                    style={"marginBottom": "8px"},
                                    children=[
                                        html.Div(
                                            style={
                                                "display": "flex",
                                                "justifyContent": "space-between",
                                                "fontSize": "11px",
                                                "color": "#6b7280",
                                                "marginBottom": "3px",
                                            },
                                            children=[
                                                html.Span("Confidence"),
                                                html.Span(f"{conf_pct}%"),
                                            ],
                                        ),
                                        html.Div(
                                            style={
                                                "backgroundColor": "#e5e7eb",
                                                "borderRadius": "4px",
                                                "height": "6px",
                                            },
                                            children=[
                                                html.Div(
                                                    style={
                                                        "backgroundColor": _COLOURS["BUY"],
                                                        "width": bar_width,
                                                        "height": "6px",
                                                        "borderRadius": "4px",
                                                    }
                                                )
                                            ],
                                        ),
                                    ],
                                ),
                                html.Div(
                                    f"Peak forecast: {row['peak_forecast']:.1f}",
                                    style={"fontSize": "12px", "color": "#374151", "marginBottom": "6px"},
                                ),
                                html.Div(
                                    row["reason"],
                                    style={"fontSize": "11px", "color": "#6b7280", "lineHeight": "1.4", "marginBottom": "10px"},
                                ),
                                # View Product link button
                                html.A(
                                    "View Product →",
                                    href=prod_url or "#",
                                    target="_blank",
                                    rel="noopener noreferrer",
                                    style={
                                        "display": "inline-block",
                                        "backgroundColor": _COLOURS["BUY"] if prod_url else "#9ca3af",
                                        "color": "white",
                                        "fontSize": "12px",
                                        "fontWeight": "bold",
                                        "padding": "6px 12px",
                                        "borderRadius": "6px",
                                        "textDecoration": "none",
                                        "letterSpacing": "0.5px",
                                        **({"pointerEvents": "none"} if not prod_url else {}),
                                    },
                                ),
                            ],
                        ),
                    ],
                )
            )

        hero_section = html.Div(
            style={
                "backgroundColor": "white",
                "borderRadius": "8px",
                "padding": "20px",
                "border": f"1px solid {_COLOURS['card_border']}",
                "boxShadow": "0 1px 4px rgba(0,0,0,0.07)",
            },
            children=[
                market_banner,
                html.H2(
                    f"{meta['flag']} Top Picks — Más Vendidos en {meta['label']}",
                    style={"color": _COLOURS["primary"], "fontSize": "17px", "marginTop": 0, "marginBottom": "16px"},
                ),
                html.Div(
                    style={"display": "flex", "gap": "16px", "flexWrap": "wrap"},
                    children=hero_items if hero_items else [
                        html.Div(
                            "No BUY recommendations for current filters.",
                            style={"color": "#6b7280", "fontStyle": "italic"},
                        )
                    ],
                ),
            ],
        ) if not top_buys.empty else html.Div()

        # ── Summary badges ────────────────────────────────────────────────
        counts = recs["action"].value_counts()
        summary_badges = []
        for action in ("BUY", "WATCH", "AVOID"):
            n = counts.get(action, 0)
            summary_badges.append(
                html.Span(
                    f"{_ACTION_ICON[action]} {action}: {n}",
                    style={
                        "backgroundColor": _COLOURS[f"{action}_BG"],
                        "color": _COLOURS[action],
                        "fontWeight": "bold",
                        "padding": "4px 12px",
                        "borderRadius": "20px",
                        "fontSize": "13px",
                        "border": f"1px solid {_COLOURS[action]}",
                    },
                )
            )

        cards = []
        for _, row in recs.iterrows():
            action = row["action"]
            sil = row["silhouette"]
            emoji = _SILHOUETTE_EMOJI.get(sil, _DEFAULT_EMOJI)
            gradient = _LIFECYCLE_GRADIENT.get(row["lifecycle"], _LIFECYCLE_GRADIENT["Stable"])
            img_url = row.get("image_url") if isinstance(row.get("image_url"), str) else None
            prod_url = row.get("product_url") if isinstance(row.get("product_url"), str) else None
            mkt_boost = float(row.get("market_boost", 1.0))
            demand_label = (
                "Alta demanda" if mkt_boost >= 1.4
                else "Demanda media" if mkt_boost >= 1.0
                else "Baja demanda"
            )
            demand_colour = "#1a7f37" if mkt_boost >= 1.4 else "#b45309" if mkt_boost >= 1.0 else "#6b7280"

            # Thumbnail: real image if available, else gradient + emoji
            # Entire thumbnail is a clickable link to the product page
            _thumb_inner = [
                html.Img(
                    src=img_url,
                    style={"width": "88px", "height": "100%", "objectFit": "cover", "display": "block", "minHeight": "80px"},
                ) if img_url else html.Div(
                    style={
                        "background": gradient, "width": "88px", "height": "100%", "minHeight": "80px",
                        "display": "flex", "flexDirection": "column",
                        "alignItems": "center", "justifyContent": "center", "gap": "4px", "padding": "8px",
                    },
                    children=[html.Div(emoji, style={"fontSize": "36px", "lineHeight": "1"})],
                ),
                # Rank badge
                html.Div(
                    f"#{row['rank']}",
                    style={
                        "position": "absolute", "top": "5px", "left": "5px",
                        "backgroundColor": "rgba(0,0,0,0.55)", "color": "white",
                        "fontWeight": "bold", "fontSize": "11px",
                        "padding": "1px 5px", "borderRadius": "4px",
                    },
                ),
                # "Ver" label at bottom when there's a product URL
                html.Div(
                    "Ver ↗",
                    style={
                        "position": "absolute", "bottom": "5px", "left": "0", "right": "0",
                        "textAlign": "center",
                        "backgroundColor": "rgba(0,0,0,0.55)",
                        "color": "white", "fontSize": "10px", "fontWeight": "bold",
                        "padding": "2px 0",
                    },
                ) if prod_url else None,
            ]
            thumbnail = html.A(
                href=prod_url or "#",
                target="_blank",
                rel="noopener noreferrer",
                style={
                    "display": "block",
                    "width": "88px",
                    "flexShrink": "0",
                    "position": "relative",
                    "overflow": "hidden",
                    "cursor": "pointer" if prod_url else "default",
                    "textDecoration": "none",
                },
                children=[c for c in _thumb_inner if c is not None],
            )

            card = html.Div(
                style={
                    "backgroundColor": _COLOURS[f"{action}_BG"],
                    "border": f"2px solid {_COLOURS[action]}",
                    "borderRadius": "10px",
                    "overflow": "hidden",
                    "display": "flex",
                    "alignItems": "stretch",
                    "gap": "0",
                },
                children=[
                    thumbnail,
                    # Info
                    html.Div(
                        style={"flex": "1", "padding": "10px 14px"},
                        children=[
                            html.Div(
                                style={"display": "flex", "alignItems": "center", "gap": "6px", "marginBottom": "2px"},
                                children=[
                                    html.Div(
                                        sil.replace("_", " ").title(),
                                        style={"fontWeight": "bold", "fontSize": "15px", "color": "#1f2937"},
                                    ),
                                    html.Span(
                                        f"{meta['flag']} {demand_label}",
                                        style={
                                            "fontSize": "9px", "fontWeight": "bold",
                                            "color": "white", "backgroundColor": demand_colour,
                                            "padding": "1px 6px", "borderRadius": "8px",
                                        },
                                    ),
                                ],
                            ),
                            html.Div(
                                f"Lifecycle: {row['lifecycle']}",
                                style={"fontSize": "11px", "color": "#6b7280"},
                            ),
                            html.Div(
                                row["reason"],
                                style={"fontSize": "12px", "color": "#374151", "marginTop": "4px"},
                            ),
                        ],
                    ),
                    # Action badge
                    html.Div(
                        style={
                            "textAlign": "center",
                            "padding": "10px 14px",
                            "minWidth": "90px",
                            "display": "flex",
                            "flexDirection": "column",
                            "justifyContent": "center",
                            "gap": "2px",
                        },
                        children=[
                            html.Div(
                                f"{_ACTION_ICON[action]} {action}",
                                style={"color": _COLOURS[action], "fontWeight": "bold", "fontSize": "14px"},
                            ),
                            html.Div(
                                f"{row['confidence']:.0%} conf.",
                                style={"fontSize": "11px", "color": "#6b7280"},
                            ),
                            html.Div(
                                f"Peak {row['peak_forecast']:.1f}",
                                style={"fontSize": "11px", "color": "#6b7280"},
                            ),
                            html.A(
                                "View →",
                                href=prod_url or "#",
                                target="_blank",
                                rel="noopener noreferrer",
                                style={
                                    "display": "inline-block",
                                    "marginTop": "6px",
                                    "backgroundColor": _COLOURS[action] if prod_url else "#d1d5db",
                                    "color": "white",
                                    "fontSize": "11px",
                                    "fontWeight": "bold",
                                    "padding": "4px 10px",
                                    "borderRadius": "5px",
                                    "textDecoration": "none",
                                    **({"pointerEvents": "none"} if not prod_url else {}),
                                },
                            ),
                        ],
                    ),
                ],
            )
            cards.append(card)

        cards_section = html.Div(
            style={
                "backgroundColor": "white",
                "borderRadius": "8px",
                "padding": "20px",
                "border": f"1px solid {_COLOURS['card_border']}",
                "boxShadow": "0 1px 4px rgba(0,0,0,0.07)",
            },
            children=[
                html.Div(
                    style={
                        "display": "flex",
                        "justifyContent": "space-between",
                        "alignItems": "center",
                        "marginBottom": "16px",
                    },
                    children=[
                        html.H2(
                            "Buying Recommendations",
                            style={
                                "margin": 0,
                                "fontSize": "17px",
                                "color": _COLOURS["primary"],
                            },
                        ),
                        html.Div(
                            style={"display": "flex", "gap": "8px"},
                            children=summary_badges,
                        ),
                    ],
                ),
                html.Div(
                    style={"display": "flex", "flexDirection": "column", "gap": "10px"},
                    children=cards,
                ),
            ],
        )

        # ── Ranking bar + updated dropdown ────────────────────────────────
        bar_fig = _build_ranking_bar(recs)
        new_options = [
            {"label": s.replace("_", " ").title(), "value": s}
            for s in recs["silhouette"].tolist()
        ]
        new_value = new_options[0]["value"] if new_options else None

        return hero_section, cards_section, bar_fig, new_options, new_value

    @app.callback(
        Output("forecast-chart", "figure"),
        Input("forecast-selector", "value"),
    )
    def update_forecast_chart(silhouette: str):
        return _build_forecast_chart(forecast_data, silhouette or "")

    return app


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app = create_recommendation_app()
    app.run(debug=True, port=8050)
