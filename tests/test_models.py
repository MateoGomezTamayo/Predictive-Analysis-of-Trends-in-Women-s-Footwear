"""Tests for evaluation metrics and business KPI functions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.evaluation import (
    rmse,
    mae,
    mape,
    trend_forecast_accuracy,
    dead_stock_reduction,
    lead_time_advantage,
    kpi_report,
)


class TestForecastMetrics:
    def test_rmse_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        assert rmse(y, y) == pytest.approx(0.0)

    def test_mae_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        assert mae(y, y) == pytest.approx(0.0)

    def test_mape_perfect_prediction(self):
        y = np.array([10.0, 20.0, 30.0])
        assert mape(y, y) == pytest.approx(0.0)

    def test_rmse_known_value(self):
        y_true = np.array([3.0, 3.0])
        y_pred = np.array([4.0, 2.0])
        assert rmse(y_true, y_pred) == pytest.approx(1.0)

    def test_mape_ignores_zero_denominator(self):
        y_true = np.array([0.0, 10.0])
        y_pred = np.array([5.0, 12.0])
        result = mape(y_true, y_pred)
        assert result == pytest.approx(20.0)  # only non-zero entry

    def test_mape_all_zeros_returns_nan(self):
        y_true = np.array([0.0, 0.0])
        y_pred = np.array([1.0, 2.0])
        assert np.isnan(mape(y_true, y_pred))


class TestTrendForecastAccuracy:
    def test_perfect_match(self):
        top5 = ["mule", "boot", "stiletto", "sandal", "platform"]
        assert trend_forecast_accuracy(top5, top5) == pytest.approx(1.0)

    def test_no_match(self):
        predicted = ["mule", "boot", "stiletto", "sandal", "platform"]
        actual = ["loafer", "sneaker", "wedge", "flat", "clog"]
        assert trend_forecast_accuracy(predicted, actual) == pytest.approx(0.0)

    def test_partial_match(self):
        predicted = ["mule", "boot", "stiletto", "sandal", "platform"]
        actual = ["mule", "boot", "loafer", "flat", "clog"]
        result = trend_forecast_accuracy(predicted, actual)
        assert result == pytest.approx(0.4)  # 2/5 match

    def test_respects_top5_limit(self):
        predicted = ["a", "b", "c", "d", "e", "f", "g"]
        actual = ["f", "g", "h", "i", "j"]
        result = trend_forecast_accuracy(predicted, actual)
        # predicted[:5] = a,b,c,d,e — none in actual[:5] = f,g,h,i,j
        assert result == pytest.approx(0.0)


class TestDeadStockReduction:
    def _make_stock(self, days_values):
        return pd.DataFrame({
            "sku": [f"S{i}" for i in range(len(days_values))],
            "days_in_stock": days_values,
        })

    def test_no_dead_stock_before(self):
        before = self._make_stock([10, 20, 30])
        after  = self._make_stock([10, 20, 30])
        assert dead_stock_reduction(before, after) == pytest.approx(0.0)

    def test_full_elimination(self):
        before = self._make_stock([100, 120, 91])
        after  = self._make_stock([10, 10, 10])
        assert dead_stock_reduction(before, after) == pytest.approx(1.0)

    def test_50_percent_reduction(self):
        before = self._make_stock([100, 100, 10, 10])
        after  = self._make_stock([10, 100, 10, 10])
        result = dead_stock_reduction(before, after)
        assert result == pytest.approx(0.5)


class TestLeadTimeAdvantage:
    def test_meets_target(self):
        result = lead_time_advantage(4)
        assert result["meets_target"] is True
        assert result["lag_weeks"] == 4

    def test_below_target(self):
        result = lead_time_advantage(2)
        assert result["meets_target"] is False

    def test_exactly_at_target(self):
        result = lead_time_advantage(3)
        assert result["meets_target"] is True


class TestKPIReport:
    def test_report_has_three_rows(self):
        before = pd.DataFrame({"sku": ["a"], "days_in_stock": [100]})
        after  = pd.DataFrame({"sku": ["a"], "days_in_stock": [10]})
        df = kpi_report(["mule"], ["mule"], before, after, 3)
        assert len(df) == 3

    def test_report_columns(self):
        before = pd.DataFrame({"sku": ["a"], "days_in_stock": [100]})
        after  = pd.DataFrame({"sku": ["a"], "days_in_stock": [10]})
        df = kpi_report(["mule"], ["mule"], before, after, 3)
        assert "KPI" in df.columns
        assert "Status" in df.columns
