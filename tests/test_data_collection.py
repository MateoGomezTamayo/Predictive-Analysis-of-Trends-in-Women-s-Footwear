"""Tests for data collection modules."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.pos_loader import POSLoader


class TestPOSLoader:
    def test_generate_mock_data_shape(self):
        loader = POSLoader(output_dir="data/raw/retail_reality")
        df = loader.generate_mock_data(n_rows=100, seed=0)
        assert len(df) == 100
        assert "transaction_date" in df.columns
        assert "sku" in df.columns
        assert "quantity" in df.columns
        assert "unit_price" in df.columns

    def test_generate_mock_data_types(self):
        loader = POSLoader(output_dir="data/raw/retail_reality")
        df = loader.generate_mock_data(n_rows=50, seed=1)
        assert pd.api.types.is_datetime64_any_dtype(df["transaction_date"])
        assert pd.api.types.is_integer_dtype(df["quantity"])
        assert pd.api.types.is_float_dtype(df["unit_price"])
        assert pd.api.types.is_bool_dtype(df["is_return"])

    def test_return_rate_is_small(self):
        loader = POSLoader(output_dir="data/raw/retail_reality")
        df = loader.generate_mock_data(n_rows=1000, seed=42)
        return_rate = df["is_return"].mean()
        assert return_rate < 0.15, "Expected < 15% returns in mock data"

    def test_standardise_column_aliases(self, tmp_path):
        csv_path = tmp_path / "pos.csv"
        df = pd.DataFrame({
            "fecha": ["2024-01-01", "2024-01-02"],
            "referencia": ["SKU-001", "SKU-002"],
            "cantidad": [2, 1],
            "precio": [100_000.0, 200_000.0],
        })
        df.to_csv(csv_path, index=False)
        loader = POSLoader(output_dir=str(tmp_path))
        result = loader.load_csv(csv_path)
        assert "transaction_date" in result.columns
        assert "sku" in result.columns
        assert "quantity" in result.columns
        assert "unit_price" in result.columns

    def test_missing_required_column_raises(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        pd.DataFrame({"fecha": ["2024-01-01"], "cantidad": [1]}).to_csv(csv_path, index=False)
        loader = POSLoader(output_dir=str(tmp_path))
        with pytest.raises(ValueError, match="missing required columns"):
            loader.load_csv(csv_path)
