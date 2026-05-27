"""
google_trends_collector.py
--------------------------
Intent Signals Layer — Phase 4: Data Collection

Wraps pytrends to fetch normalized weekly search interest for a list of
footwear keywords and saves the results as Parquet files under
data/raw/intent_signals/.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
from pytrends.request import TrendReq

logger = logging.getLogger(__name__)


class GoogleTrendsCollector:
    """Fetch weekly Google Trends data for footwear keywords.

    Parameters
    ----------
    geo:
        ISO-3166 country code for the target market (e.g. ``"CO"``).
    timeframe:
        pytrends timeframe string (e.g. ``"today 12-m"``).
    batch_size:
        Number of keywords per API request (max 5 for Google Trends).
    sleep_seconds:
        Throttle delay between consecutive API calls.
    output_dir:
        Directory where raw Parquet files will be saved.
    """

    def __init__(
        self,
        geo: str = "CO",
        timeframe: str = "today 12-m",
        batch_size: int = 5,
        sleep_seconds: float = 1.0,
        output_dir: str | Path = "data/raw/intent_signals",
    ) -> None:
        self.geo = geo
        self.timeframe = timeframe
        self.batch_size = batch_size
        self.sleep_seconds = sleep_seconds
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._pytrends = TrendReq(hl="es", tz=300)

    # ── Public API ─────────────────────────────────────────────────────────────

    def collect(self, keywords: list[str]) -> pd.DataFrame:
        """Fetch interest-over-time for *keywords* in batches.

        Returns
        -------
        pd.DataFrame
            Wide DataFrame indexed by ``date`` with one column per keyword
            containing the normalised interest score (0–100).
        """
        batches = self._split_batches(keywords)
        frames: list[pd.DataFrame] = []

        for i, batch in enumerate(batches):
            logger.info("Fetching batch %d/%d: %s", i + 1, len(batches), batch)
            df = self._fetch_batch(batch)
            if df is not None:
                frames.append(df)
            if i < len(batches) - 1:
                time.sleep(self.sleep_seconds)

        if not frames:
            logger.warning("No data returned from Google Trends.")
            return pd.DataFrame()

        result = pd.concat(frames, axis=1)
        result = result.loc[:, ~result.columns.duplicated()]
        return result

    def collect_and_save(self, keywords: list[str], filename: str = "google_trends.parquet") -> Path:
        """Fetch interest-over-time and persist to Parquet."""
        df = self.collect(keywords)
        if df.empty:
            logger.warning("Empty result — no file written.")
            return self.output_dir / filename

        out_path = self.output_dir / filename
        df.to_parquet(out_path)
        logger.info("Saved %d rows × %d columns → %s", *df.shape, out_path)
        return out_path

    def get_related_queries(self, keyword: str) -> dict[str, pd.DataFrame]:
        """Return top and rising related queries for a single keyword."""
        self._pytrends.build_payload(
            [keyword],
            geo=self.geo,
            timeframe=self.timeframe,
        )
        return self._pytrends.related_queries().get(keyword, {})

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _fetch_batch(self, keywords: list[str]) -> pd.DataFrame | None:
        try:
            self._pytrends.build_payload(
                keywords,
                geo=self.geo,
                timeframe=self.timeframe,
            )
            df = self._pytrends.interest_over_time()
            if df.empty:
                return None
            df = df.drop(columns=["isPartial"], errors="ignore")
            df.index = pd.to_datetime(df.index)
            return df
        except Exception as exc:
            logger.error("Error fetching batch %s: %s", keywords, exc)
            return None

    def _split_batches(self, keywords: list[str]) -> list[list[str]]:
        return [
            keywords[i : i + self.batch_size]
            for i in range(0, len(keywords), self.batch_size)
        ]
