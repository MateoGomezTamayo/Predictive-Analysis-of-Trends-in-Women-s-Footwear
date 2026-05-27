"""Tests for feature engineering and text normalisation modules."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.text_normalizer import StyleNormalizer, SKUAttributeExtractor, remove_accents
from src.features.feature_engineering import TimeSeriesFeatureBuilder, TrendLagAnalyzer

SAMPLE_MAP = {
    "zueco": "mule",
    "sueco": "mule",
    "mule": "mule",
    "sandalia": "sandal",
    "bota": "boot",
    "botín": "ankle_boot",
    "stiletto": "stiletto",
    "plataforma": "platform",
}


class TestRemoveAccents:
    def test_basic_accent_removal(self):
        assert remove_accents("botín") == "botin"
        assert remove_accents("TACÓN") == "tacon"

    def test_already_ascii(self):
        assert remove_accents("mule") == "mule"

    def test_empty_string(self):
        assert remove_accents("") == ""


class TestStyleNormalizer:
    def setup_method(self):
        self.normalizer = StyleNormalizer(SAMPLE_MAP)

    def test_exact_match(self):
        assert self.normalizer.normalise("zueco") == "mule"
        assert self.normalizer.normalise("mule") == "mule"

    def test_accent_insensitive(self):
        assert self.normalizer.normalise("botín") == "ankle_boot"

    def test_case_insensitive(self):
        assert self.normalizer.normalise("SANDALIA") == "sandal"

    def test_unknown_returns_unknown(self):
        assert self.normalizer.normalise("zapato_xyz_999") == "unknown"

    def test_empty_input(self):
        assert self.normalizer.normalise("") == "unknown"

    def test_none_input(self):
        assert self.normalizer.normalise(None) == "unknown"

    def test_normalise_series(self):
        s = pd.Series(["zueco", "sandalia", "desconocido"])
        result = self.normalizer.normalise_series(s)
        assert result.tolist() == ["mule", "sandal", "unknown"]


class TestSKUAttributeExtractor:
    def setup_method(self):
        self.extractor = SKUAttributeExtractor()

    def test_heel_extraction_cm(self):
        attrs = self.extractor.extract("Zapato 8cm heel cuero negro")
        assert attrs["heel_cm"] == 8.0

    def test_toe_extraction(self):
        attrs = self.extractor.extract("Stiletto punta fina charol")
        assert attrs["toe_type"] == "pointed_toe"

    def test_material_extraction(self):
        attrs = self.extractor.extract("Bota gamuza negra plataforma")
        assert attrs["material"] == "suede"

    def test_no_attributes(self):
        attrs = self.extractor.extract("Producto genérico")
        assert attrs["heel_cm"] is None
        assert attrs["toe_type"] is None
        assert attrs["material"] is None


class TestTimeSeriesFeatureBuilder:
    def setup_method(self):
        rng = np.random.default_rng(0)
        dates = pd.date_range("2023-01-01", periods=52, freq="W")
        self.df = pd.DataFrame(
            {"tacones": rng.integers(0, 100, 52), "mules": rng.integers(0, 100, 52)},
            index=dates,
        )

    def test_output_has_more_columns(self):
        builder = TimeSeriesFeatureBuilder(lag_weeks=[1, 2], rolling_windows=[4])
        result = builder.build(self.df)
        assert len(result.columns) > len(self.df.columns)

    def test_lag_columns_present(self):
        builder = TimeSeriesFeatureBuilder(lag_weeks=[1], rolling_windows=[])
        result = builder.build(self.df)
        assert "tacones_lag1w" in result.columns

    def test_rolling_columns_present(self):
        builder = TimeSeriesFeatureBuilder(lag_weeks=[], rolling_windows=[4])
        result = builder.build(self.df)
        assert "tacones_roll4w_mean" in result.columns
        assert "tacones_roll4w_std" in result.columns

    def test_row_count_preserved(self):
        builder = TimeSeriesFeatureBuilder(lag_weeks=[1], rolling_windows=[4])
        result = builder.build(self.df)
        assert len(result) == len(self.df)


class TestTrendLagAnalyzer:
    def setup_method(self):
        t = np.linspace(0, 4 * np.pi, 52)
        self.digital = pd.Series(np.sin(t), index=pd.date_range("2023-01-01", periods=52, freq="W"))
        # Sales lag by 3 weeks
        self.sales = self.digital.shift(3).fillna(0)

    def test_optimal_lag_detected(self):
        analyzer = TrendLagAnalyzer(max_lag_weeks=8)
        lag = analyzer.optimal_lag(self.digital, self.sales)
        assert lag == 3

    def test_cross_correlate_returns_dataframe(self):
        analyzer = TrendLagAnalyzer(max_lag_weeks=4)
        df = analyzer.cross_correlate(self.digital, self.sales)
        assert "lag_weeks" in df.columns
        assert "correlation" in df.columns
        assert len(df) == 5  # lags 0..4
