"""
pos_loader.py
-------------
Retail Reality Layer — Phase 4: Data Collection

Loads and standardises internal Point-of-Sale (POS) transaction logs from
CSV or database exports and saves a clean Parquet file under
data/raw/retail_reality/.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Expected columns after loading raw POS export
_REQUIRED_COLUMNS = {"transaction_date", "sku", "quantity", "unit_price"}

# Canonical column name mapping (adjust to match your POS export headers)
_COLUMN_ALIASES: dict[str, str] = {
    "fecha": "transaction_date",
    "date": "transaction_date",
    "fecha_venta": "transaction_date",
    "codigo": "sku",
    "code": "sku",
    "referencia": "sku",
    "qty": "quantity",
    "cantidad": "quantity",
    "units": "quantity",
    "precio": "unit_price",
    "price": "unit_price",
    "valor_unitario": "unit_price",
    "costo": "unit_cost",
    "cost": "unit_cost",
    "devolucion": "is_return",
    "return": "is_return",
}


class POSLoader:
    """Load and validate internal POS transaction logs.

    Parameters
    ----------
    output_dir:
        Directory where processed Parquet file will be saved.
    """

    def __init__(self, output_dir: str | Path = "data/raw/retail_reality") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ─────────────────────────────────────────────────────────────

    def load_csv(self, filepath: str | Path, **read_kwargs) -> pd.DataFrame:
        """Load a POS CSV export, standardise columns and types.

        Parameters
        ----------
        filepath:
            Path to the CSV file exported from the POS system.
        **read_kwargs:
            Extra keyword arguments forwarded to ``pd.read_csv``.

        Returns
        -------
        pd.DataFrame
            Clean transaction log.
        """
        path = Path(filepath)
        logger.info("Loading POS file: %s", path)
        df = pd.read_csv(path, **read_kwargs)
        return self._standardise(df)

    def load_and_save(
        self,
        filepath: str | Path,
        output_filename: str = "pos_transactions.parquet",
        **read_kwargs,
    ) -> Path:
        """Load, standardise and persist to Parquet."""
        df = self.load_csv(filepath, **read_kwargs)
        out_path = self.output_dir / output_filename
        df.to_parquet(out_path, index=False)
        logger.info("Saved %d transaction rows → %s", len(df), out_path)
        return out_path

    def generate_mock_data(self, n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
        """Generate synthetic POS data for development and testing."""
        import numpy as np

        rng = np.random.default_rng(seed)
        skus = [f"SKU-{i:04d}" for i in range(200)]
        dates = pd.date_range("2023-01-01", periods=365, freq="D")

        df = pd.DataFrame(
            {
                "transaction_date": rng.choice(dates, n_rows),
                "sku": rng.choice(skus, n_rows),
                "quantity": rng.integers(1, 6, n_rows),
                "unit_price": rng.uniform(50_000, 500_000, n_rows).round(0),
                "unit_cost": rng.uniform(25_000, 300_000, n_rows).round(0),
                "is_return": rng.choice([False, True], n_rows, p=[0.95, 0.05]),
            }
        )
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        df = df.sort_values("transaction_date").reset_index(drop=True)
        logger.info("Generated %d mock POS rows.", len(df))
        return df

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _standardise(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.rename(columns={k: v for k, v in _COLUMN_ALIASES.items() if k in df.columns})

        missing = _REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"POS file missing required columns: {missing}")

        df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
        df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
        df["sku"] = df["sku"].astype(str).str.strip().str.upper()

        if "is_return" in df.columns:
            df["is_return"] = df["is_return"].astype(bool)
        else:
            df["is_return"] = False

        before = len(df)
        df = df.dropna(subset=["transaction_date", "sku", "unit_price"])
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d rows with null values.", dropped)

        return df.reset_index(drop=True)
