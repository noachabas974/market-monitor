"""Market Monitor Dash application."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from functools import lru_cache

import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

from src.analytics.metrics import annualised_vol, daily_returns, drawdown, sharpe_ratio, var_hist
from src.data.source import build_default_source

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

TICKERS = ["AAPL", "MSFT", "NVDA", "SP500"]
SOURCE = build_default_source()

app = Dash(__name__)
app.title = "Market Monitor"
server = app.server


@lru_cache(maxsize=64)
def _load_metrics(ticker: str, refresh_bucket: int) -> tuple[go.Figure, go.Figure, str]:
    """Fetch series, compute risk metrics, and build figures (cached per refresh tick)."""
    end = date.today()
    start = end - timedelta(days=180)
    df = SOURCE.history(ticker, start, end)
    close = df["close"]
    rets = daily_returns(close)
    dd = drawdown(close)

    period_ret = (close.iloc[-1] / close.iloc[0] - 1.0) * 100.0
    vol = annualised_vol(rets) * 100.0
    sharpe = sharpe_ratio(rets)
    var99 = var_hist(rets, level=0.99) * 100.0
    max_dd = dd.min() * 100.0

    price_fig = px.line(
        x=close.index,
        y=close.values,
        title=f"{ticker} — Close Price (6M Daily)",
        labels={"x": "Date", "y": "Price"},
    )
    dd_fig = px.area(
        x=dd.index,
        y=dd.values * 100.0,
        title=f"{ticker} — Drawdown (%)",
        labels={"x": "Date", "y": "Drawdown (%)"},
    )
    summary = (
        f"Last: {close.iloc[-1]:.2f} | "
        f"Return (6M): {period_ret:+.2f}% | "
        f"Ann. Vol: {vol:.2f}% | "
        f"Sharpe: {sharpe:.2f} | "
        f"VaR 99% (1d): {var99:.2f}% | "
        f"Max DD: {max_dd:.2f}%"
    )
    return price_fig, dd_fig, summary


app.layout = html.Div(
    style={"fontFamily": "sans-serif", "maxWidth": "1100px", "margin": "0 auto", "padding": "20px"},
    children=[
        html.H1("Market Monitor"),
        html.Div(
            style={"maxWidth": "300px", "marginBottom": "16px"},
            children=[
                html.Label("Instrument"),
                dcc.Dropdown(
                    id="ticker",
                    options=[{"label": t, "value": t} for t in TICKERS],
                    value="AAPL",
                    clearable=False,
                ),
            ],
        ),
        html.Div(
            id="kpi-banner",
            style={
                "padding": "12px",
                "backgroundColor": "#f4f6f8",
                "borderRadius": "6px",
                "fontWeight": "bold",
                "marginBottom": "16px",
            },
        ),
        dcc.Graph(id="price-chart"),
        dcc.Graph(id="drawdown-chart"),
        dcc.Interval(id="tick", interval=60_000, n_intervals=0),
    ],
)


@app.callback(
    Output("price-chart", "figure"),
    Output("drawdown-chart", "figure"),
    Output("kpi-banner", "children"),
    Input("ticker", "value"),
    Input("tick", "n_intervals"),
)
def update_dashboard(ticker: str, n_intervals: int) -> tuple[go.Figure, go.Figure, str]:
    """Update price chart, drawdown chart, and risk KPIs on selection or interval tick."""
    log.info("Refreshing dashboard for %s (tick=%s)", ticker, n_intervals)
    return _load_metrics(ticker, n_intervals)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050, debug=False)
