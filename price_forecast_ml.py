"""Simple ARIMA point forecast with confidence interval (statsmodels).

Educational use only—not investment advice. Confidence bands reflect model
uncertainty, not a guarantee of future prices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError:
    ARIMA = None  # type: ignore[misc, assignment]

from pandas.tseries.offsets import BDay


@dataclass
class ForecastResult:
    forecast_dates: list[pd.Timestamp]
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    model_order: tuple[int, int, int]
    n_obs: int


def arima_forecast_confidence(
    price_df: pd.DataFrame,
    *,
    horizon: int = 30,
    confidence: float = 0.95,
    min_obs: int = 50,
) -> ForecastResult | None:
    """
    Fit ARIMA on daily close; return multi-step forecast with asymptotic CI.

    `price_df` must include `report_date` and `close`, sorted ascending.
    """
    if ARIMA is None:
        return None

    if price_df.empty or len(price_df) < min_obs:
        return None

    df = price_df.sort_values("report_date").dropna(subset=["close"])
    y = df["close"].astype(float).values
    if len(y) < min_obs or not np.all(np.isfinite(y)):
        return None

    alpha = 1.0 - confidence
    orders: list[tuple[int, int, int]] = [(2, 1, 2), (1, 1, 1), (1, 1, 0), (0, 1, 1)]
    res_fit = None
    used_order = (1, 1, 1)

    for order in orders:
        try:
            res_fit = ARIMA(y, order=order).fit()
            used_order = order
            break
        except Exception:
            continue

    if res_fit is None:
        return None

    try:
        fc = res_fit.get_forecast(steps=horizon)
        pred = np.asarray(fc.predicted_mean, dtype=float)
        conf_int = fc.conf_int(alpha=alpha)
        lower = np.asarray(conf_int.iloc[:, 0], dtype=float)
        upper = np.asarray(conf_int.iloc[:, 1], dtype=float)
    except Exception:
        return None

    last_dt = pd.Timestamp(df["report_date"].iloc[-1])
    future_dates: list[pd.Timestamp] = []
    d = last_dt
    for _ in range(horizon):
        d = d + BDay(1)
        future_dates.append(d)

    return ForecastResult(
        forecast_dates=future_dates,
        point=pred,
        lower=lower,
        upper=upper,
        model_order=used_order,
        n_obs=len(y),
    )


def build_forecast_chart_figure(
    hist_df: pd.DataFrame,
    fc: ForecastResult,
    symbol: str,
):
    """Plotly figure: history + forecast line + shaded confidence band."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["report_date"],
            y=hist_df["close"],
            name="History",
            line=dict(color="#5f3a73", width=2),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Close: $%{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc.forecast_dates,
            y=fc.lower,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc.forecast_dates,
            y=fc.upper,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(196, 74, 122, 0.22)",
            name="~95% interval",
            hovertemplate="Upper: $%{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc.forecast_dates,
            y=fc.point,
            name="ARIMA forecast",
            line=dict(color="#c44a7a", width=2, dash="dash"),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Forecast: $%{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{symbol} — ML outlook (ARIMA {fc.model_order}, n={fc.n_obs})",
        template="plotly_white",
        height=440,
        paper_bgcolor="rgba(255,255,255,0.5)",
        plot_bgcolor="rgba(255,255,255,0.35)",
        font=dict(color="#1e1428"),
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="rgba(90,70,100,0.12)"),
        yaxis=dict(title="Price (USD)", gridcolor="rgba(90,70,100,0.12)"),
    )
    return fig
