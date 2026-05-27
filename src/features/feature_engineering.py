"""
feature_engineering.py
-----------------------
Phase 6: Data Preparation & Feature Engineering

Builds the primary feature matrix used by clustering and forecasting models
by merging the three data layers (intent, market, retail) and computing
lag/rolling statistical features over the time dimension.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TimeSeriesFeatureBuilder:
    """Build time-series features from weekly trend signals.

    Parameters
    ----------
    lag_weeks:
        List of lag offsets (in weeks) for which to create lag features.
    rolling_windows:
        List of rolling window sizes (in weeks) for mean and std features.
    """

    def __init__(
        self,
        lag_weeks: list[int] | None = None,
        rolling_windows: list[int] | None = None,
    ) -> None:
        self.lag_weeks = lag_weeks or [1, 2, 4, 8]
        self.rolling_windows = rolling_windows or [4, 8, 12]

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add lag and rolling features to *df*.

        Parameters
        ----------
        df:
            Wide DataFrame indexed by ``date`` (weekly frequency), one column
            per keyword/silhouette with the raw interest score.

        Returns
        -------
        pd.DataFrame
            Extended DataFrame with original + engineered columns.
        """
        df = df.copy().sort_index()
        target_cols = df.columns.tolist()
        new_frames: list[pd.DataFrame] = [df]

        for col in target_cols:
            for lag in self.lag_weeks:
                new_frames.append(
                    df[[col]].shift(lag).rename(columns={col: f"{col}_lag{lag}w"})
                )
            for window in self.rolling_windows:
                roll = df[col].rolling(window, min_periods=1)
                new_frames.append(
                    roll.mean()
                    .to_frame(f"{col}_roll{window}w_mean")
                )
                new_frames.append(
                    roll.std()
                    .to_frame(f"{col}_roll{window}w_std")
                )

        result = pd.concat(new_frames, axis=1)
        logger.info(
            "Feature matrix: %d rows × %d columns (from %d originals).",
            len(result),
            len(result.columns),
            len(target_cols),
        )
        return result


class TrendLagAnalyzer:
    """Measure the cross-correlation lag between digital signals and retail sales.

    Implements Phase 5 EDA: quantifying the lead time from digital spike to
    local retail demand peak.

    Parameters
    ----------
    max_lag_weeks:
        Maximum lag (in weeks) to evaluate.
    """

    def __init__(self, max_lag_weeks: int = 12) -> None:
        self.max_lag_weeks = max_lag_weeks

    def cross_correlate(
        self,
        digital_signal: pd.Series,
        sales_signal: pd.Series,
    ) -> pd.DataFrame:
        """Compute cross-correlation between two time series across lags.

        Returns
        -------
        pd.DataFrame
            Columns: ``lag_weeks``, ``correlation``.
        """
        rows = []
        for lag in range(0, self.max_lag_weeks + 1):
            shifted = digital_signal.shift(lag)
            common = pd.concat([shifted, sales_signal], axis=1).dropna()
            if len(common) < 3:
                continue
            corr = common.iloc[:, 0].corr(common.iloc[:, 1])
            rows.append({"lag_weeks": lag, "correlation": corr})
        return pd.DataFrame(rows)

    def optimal_lag(
        self,
        digital_signal: pd.Series,
        sales_signal: pd.Series,
    ) -> int:
        """Return the lag (weeks) that maximises Pearson correlation."""
        df = self.cross_correlate(digital_signal, sales_signal)
        if df.empty:
            return 0
        return int(df.loc[df["correlation"].idxmax(), "lag_weeks"])


class FeatureMatrixBuilder:
    """Merge intent, market and retail layers into a unified feature matrix.

    Parameters
    ----------
    silhouette_column:
        Column name containing the normalised silhouette token.
    date_column:
        Column name for the weekly date.
    """

    def __init__(
        self,
        silhouette_column: str = "silhouette",
        date_column: str = "week",
    ) -> None:
        self.silhouette_column = silhouette_column
        self.date_column = date_column

    def merge(
        self,
        intent_df: pd.DataFrame,
        market_df: pd.DataFrame,
        retail_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Left-join intent → market → retail on (week, silhouette).

        All DataFrames must contain ``date_column`` and ``silhouette_column``.
        Missing values after the join are forward-filled then zero-filled.
        """
        key = [self.date_column, self.silhouette_column]
        merged = (
            intent_df.merge(market_df, on=key, how="left", suffixes=("_intent", "_market"))
            .merge(retail_df, on=key, how="left")
        )
        merged = merged.sort_values(key).reset_index(drop=True)
        numeric_cols = merged.select_dtypes(include="number").columns
        merged[numeric_cols] = merged[numeric_cols].ffill().fillna(0)
        logger.info("Unified feature matrix: %d rows × %d columns.", *merged.shape)
        return merged
