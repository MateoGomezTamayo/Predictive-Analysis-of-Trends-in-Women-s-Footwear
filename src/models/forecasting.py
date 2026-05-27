"""
forecasting.py
--------------
Phase 7: Modeling — Time-Series Forecasting

Wraps Facebook Prophet and a Keras LSTM model to forecast weekly search
interest / sales volume per footwear silhouette. Detects inflection points
(introduction → peak transition) by analysing the derivative of the
forecast curve.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Prophet wrapper ─────────────────────────────────────────────────────────

class ProphetForecaster:
    """Thin wrapper around Facebook Prophet for weekly trend forecasting.

    Parameters
    ----------
    seasonality_mode:
        ``"additive"`` or ``"multiplicative"``.
    yearly_seasonality, weekly_seasonality:
        Enable built-in seasonality components.
    changepoint_prior_scale:
        Flexibility of the trend changepoints (higher → more flexible).
    forecast_horizon_weeks:
        Number of future weeks to forecast.
    """

    def __init__(
        self,
        seasonality_mode: str = "multiplicative",
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        changepoint_prior_scale: float = 0.05,
        forecast_horizon_weeks: int = 8,
    ) -> None:
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.forecast_horizon_weeks = forecast_horizon_weeks
        self._model = None

    def fit(self, series: pd.Series) -> "ProphetForecaster":
        """Fit Prophet on *series* (DatetimeIndex, float values).

        The series is auto-resampled to weekly frequency if needed.
        """
        try:
            from prophet import Prophet
        except ImportError as e:
            raise ImportError("Install prophet: pip install prophet") from e

        df = self._to_prophet_df(series)
        self._model = Prophet(
            seasonality_mode=self.seasonality_mode,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            changepoint_prior_scale=self.changepoint_prior_scale,
        )
        self._model.fit(df)
        logger.info("ProphetForecaster fitted on %d data points.", len(df))
        return self

    def predict(self) -> pd.DataFrame:
        """Generate forecast for the configured horizon.

        Returns
        -------
        pd.DataFrame
            Columns: ``ds``, ``yhat``, ``yhat_lower``, ``yhat_upper``.
        """
        if self._model is None:
            raise RuntimeError("Call fit() before predict().")
        future = self._model.make_future_dataframe(
            periods=self.forecast_horizon_weeks, freq="W"
        )
        forecast = self._model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "trend"]]

    def detect_inflection(self, forecast: pd.DataFrame) -> pd.Timestamp | None:
        """Return the week where trend acceleration peaks (inflection point).

        This corresponds to the transition from *Introduction* to *Growth*
        phase on the adoption curve.
        """
        trend = forecast["trend"].values
        second_derivative = np.gradient(np.gradient(trend))
        idx = int(np.argmax(second_derivative))
        inflection_date = forecast.iloc[idx]["ds"]
        logger.info("Inflection point detected at: %s", inflection_date)
        return pd.Timestamp(inflection_date)

    def _to_prophet_df(self, series: pd.Series) -> pd.DataFrame:
        df = series.resample("W").mean().ffill().reset_index()
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"])
        return df


# ── LSTM wrapper ─────────────────────────────────────────────────────────────

class LSTMForecaster:
    """LSTM-based time-series forecaster for trend signal prediction.

    Parameters
    ----------
    look_back:
        Number of past weeks used as input sequence.
    units:
        List of hidden units per LSTM layer.
    dropout:
        Dropout rate between LSTM layers.
    epochs:
        Training epochs.
    batch_size:
        Mini-batch size during training.
    forecast_horizon_weeks:
        Steps to forecast after training window.
    """

    def __init__(
        self,
        look_back: int = 12,
        units: list[int] | None = None,
        dropout: float = 0.2,
        epochs: int = 100,
        batch_size: int = 16,
        forecast_horizon_weeks: int = 8,
    ) -> None:
        self.look_back = look_back
        self.units = units or [64, 32]
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.forecast_horizon_weeks = forecast_horizon_weeks
        self._model = None
        self._scaler = None

    def fit(self, series: pd.Series) -> "LSTMForecaster":
        """Train the LSTM on *series*."""
        try:
            from sklearn.preprocessing import MinMaxScaler
            import tensorflow as tf
            from tensorflow.keras import layers, models
        except ImportError as e:
            raise ImportError("Install tensorflow: pip install tensorflow") from e

        values = series.resample("W").mean().ffill().values.reshape(-1, 1)
        self._scaler = MinMaxScaler()
        scaled = self._scaler.fit_transform(values)

        X, y = self._create_sequences(scaled)
        if len(X) == 0:
            raise ValueError(
                f"Not enough data for look_back={self.look_back}. "
                f"Need at least {self.look_back + 1} data points."
            )

        model = models.Sequential()
        for i, u in enumerate(self.units):
            return_seq = i < len(self.units) - 1
            model.add(layers.LSTM(u, return_sequences=return_seq))
            model.add(layers.Dropout(self.dropout))
        model.add(layers.Dense(1))
        model.compile(optimizer="adam", loss="mse")

        model.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            verbose=0,
        )
        self._model = model
        self._last_sequence = scaled[-self.look_back :]
        logger.info("LSTMForecaster trained for %d epochs.", self.epochs)
        return self

    def predict(self) -> np.ndarray:
        """Iteratively forecast *forecast_horizon_weeks* steps ahead."""
        if self._model is None:
            raise RuntimeError("Call fit() before predict().")

        sequence = self._last_sequence.copy()
        predictions = []
        for _ in range(self.forecast_horizon_weeks):
            x = sequence[-self.look_back :].reshape(1, self.look_back, 1)
            pred = self._model.predict(x, verbose=0)[0, 0]
            predictions.append(pred)
            sequence = np.append(sequence, [[pred]], axis=0)

        return self._scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()

    def _create_sequences(
        self, data: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(len(data) - self.look_back):
            X.append(data[i : i + self.look_back, 0])
            y.append(data[i + self.look_back, 0])
        return np.array(X).reshape(-1, self.look_back, 1), np.array(y)
