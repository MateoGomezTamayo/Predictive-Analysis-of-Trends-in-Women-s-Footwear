"""
app.py
------
Entry point for the Women's Footwear Recommendation App.

Tries to load real model outputs from data/processed/engineered/.
Falls back to mock data automatically if files are not found.

Usage
-----
    # Option 1 — direct Python
    python app.py

    # Option 2 — as module
    python -m src.visualization.recommendation_app

    # Option 3 — with gunicorn (production)
    gunicorn app:server

The Dash app will be available at http://127.0.0.1:8050
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Optional: load KPI results ────────────────────────────────────────────────
kpi_df = None
_kpi_path = ROOT / "data" / "processed" / "engineered" / "kpi_report.parquet"
if _kpi_path.exists():
    import pandas as pd
    kpi_df = pd.read_parquet(_kpi_path)

# ── Build the app ─────────────────────────────────────────────────────────────
from src.visualization.recommendation_app import create_recommendation_app  # noqa: E402

app = create_recommendation_app(kpi_df=kpi_df)
server = app.server   # for gunicorn: gunicorn app:server

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Women's Footwear Trend Recommender")
    print("  http://127.0.0.1:8050")
    print("=" * 60 + "\n")
    app.run(debug=True, port=8050)
