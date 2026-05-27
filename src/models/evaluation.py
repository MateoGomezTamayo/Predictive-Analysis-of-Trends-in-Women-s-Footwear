"""
evaluation.py
-------------
Phase 8: Evaluation

Computes business KPIs and model performance metrics for both the
clustering and forecasting models.

Business KPIs
-------------
- Trend Forecast Accuracy  : ≥ 80% top-5 silhouette match rate
- Dead Stock Reduction     : ≥ 15% reduction first cycle
- Lead Time Advantage      : 3–4 weeks competitive advance
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger(__name__)


# ── Forecasting evaluation ────────────────────────────────────────────────────

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(mean_absolute_error(y_true, y_pred))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (excludes zeros in denominator)."""
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_forecasts(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    value_col: str = "sales",
    silhouette_col: str = "silhouette",
) -> pd.DataFrame:
    """Compute RMSE, MAE and MAPE per silhouette.

    Parameters
    ----------
    actual, predicted:
        DataFrames with at least ``silhouette_col`` and ``value_col``.

    Returns
    -------
    pd.DataFrame
        Indexed by silhouette with columns: ``rmse``, ``mae``, ``mape``.
    """
    merged = actual.merge(predicted, on=silhouette_col, suffixes=("_actual", "_pred"))
    results = []
    for sil, grp in merged.groupby(silhouette_col):
        y_true = grp[f"{value_col}_actual"].values
        y_pred = grp[f"{value_col}_pred"].values
        results.append(
            {
                silhouette_col: sil,
                "rmse": rmse(y_true, y_pred),
                "mae": mae(y_true, y_pred),
                "mape": mape(y_true, y_pred),
            }
        )
    return pd.DataFrame(results).set_index(silhouette_col)


# ── Business KPI evaluation ──────────────────────────────────────────────────

def trend_forecast_accuracy(
    predicted_top5: list[str],
    actual_top5: list[str],
) -> float:
    """Compute the match rate between predicted and actual top-5 silhouettes.

    Returns
    -------
    float
        Value in [0, 1].  Target: ≥ 0.80.
    """
    predicted_set = set(predicted_top5[:5])
    actual_set = set(actual_top5[:5])
    accuracy = len(predicted_set & actual_set) / max(len(actual_set), 1)
    logger.info(
        "Trend Forecast Accuracy: %.2f  (predicted=%s | actual=%s)",
        accuracy,
        predicted_top5,
        actual_top5,
    )
    return accuracy


def dead_stock_reduction(
    stock_before: pd.DataFrame,
    stock_after: pd.DataFrame,
    threshold_days: int = 90,
    sku_col: str = "sku",
    days_col: str = "days_in_stock",
) -> float:
    """Compute the proportional reduction in dead-stock SKUs.

    A SKU is considered dead stock if it has been sitting for more than
    *threshold_days* days.

    Returns
    -------
    float
        Reduction rate in [0, 1].  Target: ≥ 0.15.
    """
    dead_before = (stock_before[days_col] > threshold_days).sum()
    dead_after = (stock_after[days_col] > threshold_days).sum()
    if dead_before == 0:
        logger.warning("No dead stock found in baseline; reduction is 0.")
        return 0.0
    reduction = (dead_before - dead_after) / dead_before
    logger.info(
        "Dead Stock Reduction: %.2f  (before=%d | after=%d | threshold=%d days)",
        reduction,
        dead_before,
        dead_after,
        threshold_days,
    )
    return float(reduction)


def lead_time_advantage(optimal_lag_weeks: int) -> dict:
    """Summarise whether the detected digital-to-retail lag meets the KPI.

    Parameters
    ----------
    optimal_lag_weeks:
        The cross-correlation optimal lag identified in Phase 5 EDA.

    Returns
    -------
    dict
        Keys: ``lag_weeks``, ``meets_target``, ``target_weeks``.
    """
    target = 3
    result = {
        "lag_weeks": optimal_lag_weeks,
        "meets_target": optimal_lag_weeks >= target,
        "target_weeks": target,
    }
    status = "PASS" if result["meets_target"] else "FAIL"
    logger.info(
        "Lead Time Advantage: %d weeks  [%s]  (target ≥ %d weeks)",
        optimal_lag_weeks,
        status,
        target,
    )
    return result


def kpi_report(
    predicted_top5: list[str],
    actual_top5: list[str],
    stock_before: pd.DataFrame,
    stock_after: pd.DataFrame,
    optimal_lag_weeks: int,
) -> pd.DataFrame:
    """Generate a consolidated KPI report DataFrame."""
    accuracy = trend_forecast_accuracy(predicted_top5, actual_top5)
    reduction = dead_stock_reduction(stock_before, stock_after)
    lead = lead_time_advantage(optimal_lag_weeks)

    rows = [
        {
            "KPI": "Trend Forecast Accuracy",
            "Value": f"{accuracy:.1%}",
            "Target": "≥ 80%",
            "Status": "PASS" if accuracy >= 0.80 else "FAIL",
        },
        {
            "KPI": "Dead Stock Reduction",
            "Value": f"{reduction:.1%}",
            "Target": "≥ 15%",
            "Status": "PASS" if reduction >= 0.15 else "FAIL",
        },
        {
            "KPI": "Lead Time Advantage",
            "Value": f"{lead['lag_weeks']} weeks",
            "Target": "≥ 3 weeks",
            "Status": "PASS" if lead["meets_target"] else "FAIL",
        },
    ]
    return pd.DataFrame(rows)
