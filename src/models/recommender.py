"""
recommender.py
--------------
Recommendation Engine

Combines cluster lifecycle labels and Prophet forecast peaks to generate
ranked, actionable buying/inventory recommendations per silhouette.

Actions
-------
- BUY   : Rising trend + high forecast peak → increase purchase order
- WATCH : Stable / moderate trend → hold current stock level
- AVOID : Declining trend + low forecast → reduce or clear stock

Usage
-----
    from src.models.recommender import FootwearRecommender

    rec = FootwearRecommender(
        forecast_ranking=ranking_df,         # from notebook 08
        cluster_labels=labels_series,        # from FootwearClusterer
        cluster_profile=profile_df,          # from FootwearClusterer
    )
    recommendations = rec.recommend(top_n=5, season="spring_summer")
"""
from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Action labels
Action = Literal["BUY", "WATCH", "AVOID"]

# Lifecycle labels mapped from cluster behaviour
LIFECYCLE_RISING = "Rising"
LIFECYCLE_STABLE = "Stable"
LIFECYCLE_DECLINING = "Declining"

# Market demand multipliers — how much each silhouette over/under-indexes
# in a given market relative to global baseline (1.0).
_MARKET_BOOSTS: dict[str, dict[str, float]] = {
    "colombia": {
        "heel": 1.9, "platform": 1.7, "mule": 1.6, "sandal": 1.5,
        "wedge": 1.4, "slide": 1.4, "bootie": 1.2, "espadrille": 1.2,
        "ankle_boot": 1.1, "flat": 0.9, "loafer": 0.8, "sneaker": 0.8,
        "oxford": 0.7, "knee_boot": 0.7, "over_knee_boot": 0.6,
    },
    "mexico": {
        "heel": 1.8, "sandal": 1.6, "mule": 1.5, "platform": 1.4,
        "wedge": 1.4, "slide": 1.3, "espadrille": 1.3, "bootie": 1.2,
        "ankle_boot": 1.1, "flat": 1.0, "sneaker": 1.0, "loafer": 0.8,
        "oxford": 0.7, "knee_boot": 0.7, "over_knee_boot": 0.5,
    },
    "brazil": {
        "sandal": 2.0, "platform": 1.8, "wedge": 1.6, "slide": 1.5,
        "mule": 1.5, "heel": 1.3, "espadrille": 1.3, "flat": 1.1,
        "sneaker": 1.1, "ankle_boot": 0.9, "loafer": 0.8, "oxford": 0.7,
        "bootie": 0.8, "knee_boot": 0.6, "over_knee_boot": 0.5,
    },
    "usa": {
        "sneaker": 1.8, "loafer": 1.5, "ankle_boot": 1.4, "oxford": 1.3,
        "flat": 1.3, "sandal": 1.2, "bootie": 1.2, "knee_boot": 1.1,
        "mule": 1.1, "heel": 1.0, "wedge": 1.0, "slide": 1.3,
        "platform": 0.9, "espadrille": 0.9, "over_knee_boot": 0.8,
    },
    "global": {},  # no boost applied
}

# Seasonal relevance — which silhouettes fit each season
_SEASON_RELEVANCE: dict[str, set[str]] = {
    "spring_summer": {
        "sandal", "wedge", "mule", "espadrille", "flat", "sneaker",
        "platform", "slide",
    },
    "fall_winter": {
        "ankle_boot", "knee_boot", "over_knee_boot", "heel", "loafer",
        "oxford", "moccasin", "bootie",
    },
    "all": set(),  # empty = no filter
}


class FootwearRecommender:
    """Generate ranked inventory recommendations based on models outputs.

    Parameters
    ----------
    forecast_ranking : pd.DataFrame
        Must contain columns: ``silhouette``, ``peak_forecast``,
        ``peak_week`` (optional), ``avg_forecast`` (optional).
        Produced by notebook 08.
    cluster_labels : pd.Series
        Index = silhouette name, values = cluster integer label.
        Produced by ``FootwearClusterer.fit_predict()``.
    cluster_profile : pd.DataFrame
        Output of ``FootwearClusterer.cluster_profile()``.
        Index = cluster integer, columns = feature names.
    trend_velocity : pd.Series, optional
        Index = silhouette, values = slope of last 4 weeks (positive=up).
        If not provided, estimated from ``forecast_ranking``.
    """

    def __init__(
        self,
        forecast_ranking: pd.DataFrame,
        cluster_labels: pd.Series,
        cluster_profile: pd.DataFrame,
        trend_velocity: pd.Series | None = None,
    ) -> None:
        self._ranking = forecast_ranking.copy()
        self._labels = cluster_labels.copy()
        self._profile = cluster_profile.copy()
        self._velocity = trend_velocity

        # Ensure silhouette column exists
        if "silhouette" not in self._ranking.columns:
            if self._ranking.index.name == "silhouette":
                self._ranking = self._ranking.reset_index()
            else:
                self._ranking.insert(0, "silhouette", self._ranking.index)

        self._lifecycle_map: dict[int, str] = self._assign_lifecycles()

    # ── Lifecycle assignment ──────────────────────────────────────────────────

    def _assign_lifecycles(self) -> dict[int, str]:
        """Classify each cluster as Rising / Stable / Declining.

        Uses the mean of the first feature column as a proxy for overall
        trend intensity.  Clusters are ranked by this mean:
          - top tercile   → Rising
          - middle tercile → Stable
          - bottom tercile → Declining
        """
        if self._profile.empty:
            return {}

        numeric_cols = self._profile.select_dtypes(include="number").columns.tolist()
        if not numeric_cols:
            return {k: LIFECYCLE_STABLE for k in self._profile.index}

        mean_intensity = self._profile[numeric_cols].mean(axis=1)
        n = len(mean_intensity)
        sorted_idx = mean_intensity.sort_values(ascending=False).index

        result: dict[int, str] = {}
        for rank, cluster_id in enumerate(sorted_idx):
            if rank < max(1, n // 3):
                result[int(cluster_id)] = LIFECYCLE_RISING
            elif rank < max(2, 2 * n // 3):
                result[int(cluster_id)] = LIFECYCLE_STABLE
            else:
                result[int(cluster_id)] = LIFECYCLE_DECLINING

        logger.info("Cluster lifecycle map: %s", result)
        return result

    # ── Action scoring ────────────────────────────────────────────────────────

    def _compute_action(
        self,
        lifecycle: str,
        peak_forecast: float,
        velocity: float,
        global_max: float,
    ) -> tuple[Action, float, str]:
        """Return (action, confidence [0–1], human-readable reason)."""
        # Normalise peak to [0,1]
        norm_peak = min(peak_forecast / global_max, 1.0) if global_max > 0 else 0.5

        if lifecycle == LIFECYCLE_RISING:
            if norm_peak >= 0.6:
                return (
                    "BUY",
                    round(0.6 + 0.4 * norm_peak, 2),
                    "Rising lifecycle + strong forecast peak — increase purchase order.",
                )
            return (
                "WATCH",
                round(0.4 + 0.3 * norm_peak, 2),
                "Rising lifecycle but moderate forecast — monitor weekly.",
            )
        elif lifecycle == LIFECYCLE_STABLE:
            if velocity > 0 and norm_peak >= 0.5:
                return (
                    "BUY",
                    round(0.45 + 0.3 * norm_peak, 2),
                    "Stable lifecycle with positive momentum — opportunistic buy.",
                )
            return (
                "WATCH",
                round(0.50, 2),
                "Stable lifecycle — maintain current stock levels.",
            )
        else:  # DECLINING
            return (
                "AVOID",
                round(max(0.1, 1.0 - norm_peak), 2),
                "Declining lifecycle + low forecast — reduce or clear inventory.",
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def recommend(
        self,
        top_n: int = 10,
        season: str = "all",
        market: str = "global",
    ) -> pd.DataFrame:
        """Generate ranked recommendations.

        Parameters
        ----------
        top_n:
            Maximum number of recommendations to return.
        season:
            ``"spring_summer"`` | ``"fall_winter"`` | ``"all"``
            Filters out silhouettes that do not belong to the season.
        market:
            ``"global"`` | ``"colombia"`` | ``"mexico"`` | ``"brazil"`` | ``"usa"``
            Applies demand multipliers that re-rank silhouettes for the
            selected market.  ``"global"`` means no boost is applied.

        Returns
        -------
        pd.DataFrame
            Columns: ``rank``, ``silhouette``, ``action``, ``lifecycle``,
            ``peak_forecast``, ``confidence``, ``reason``.
            Sorted by score (BUY first, then WATCH, then AVOID),
            then by ``peak_forecast`` descending.
        """
        df = self._ranking.copy()

        # ── Market boost ──────────────────────────────────────────────────
        boosts = _MARKET_BOOSTS.get(market.lower(), {})
        # Capture baseline max BEFORE boosting so normalization stays anchored
        _pre_boost_max = float(df["peak_forecast"].max()) if "peak_forecast" in df.columns else 1.0
        if boosts and "peak_forecast" in df.columns:
            df["peak_forecast"] = df.apply(
                lambda r: round(r["peak_forecast"] * boosts.get(r["silhouette"], 1.0), 1),
                axis=1,
            )
            if "avg_forecast" in df.columns:
                df["avg_forecast"] = df.apply(
                    lambda r: round(r["avg_forecast"] * boosts.get(r["silhouette"], 1.0), 1),
                    axis=1,
                )
        # Store per-row market demand factor for UI display
        df["market_boost"] = df["silhouette"].map(lambda s: boosts.get(s, 1.0) if boosts else 1.0)

        # ── Season filter ─────────────────────────────────────────────────
        relevant = _SEASON_RELEVANCE.get(season, set())
        if relevant:
            mask = df["silhouette"].str.lower().isin(relevant)
            df = df[mask]
            if df.empty:
                logger.warning(
                    "Season filter '%s' removed all silhouettes. Returning unfiltered.",
                    season,
                )
                df = self._ranking.copy()

        # ── Enrich with cluster + lifecycle ───────────────────────────────
        df["cluster"] = df["silhouette"].map(self._labels)
        df["lifecycle"] = df["cluster"].map(self._lifecycle_map).fillna(LIFECYCLE_STABLE)

        # ── Velocity ──────────────────────────────────────────────────────
        if self._velocity is not None:
            df["velocity"] = df["silhouette"].map(self._velocity).fillna(0.0)
        elif "avg_forecast" in df.columns and "peak_forecast" in df.columns:
            df["velocity"] = df["peak_forecast"] - df["avg_forecast"]
        else:
            df["velocity"] = 0.0

        # ── Compute action per row ─────────────────────────────────────────
        peak_col = "peak_forecast" if "peak_forecast" in df.columns else df.columns[1]
        # Normalise against pre-boost max so boosts directly change action thresholds
        global_max = _pre_boost_max

        actions, confidences, reasons = [], [], []
        for _, row in df.iterrows():
            a, c, r = self._compute_action(
                lifecycle=row["lifecycle"],
                peak_forecast=float(row[peak_col]),
                velocity=float(row.get("velocity", 0.0)),
                global_max=float(global_max),
            )
            actions.append(a)
            confidences.append(c)
            reasons.append(r)

        df["action"] = actions
        df["confidence"] = confidences
        df["reason"] = reasons

        # ── Market action override ────────────────────────────────────────
        # High local demand (boost ≥ 1.4) → upgrade action one step
        # Low local demand (boost ≤ 0.75) → downgrade action one step
        if boosts:
            MARKET_LABEL = market.title()
            for idx, row in df.iterrows():
                b = row["market_boost"]
                a = row["action"]
                if b >= 1.4 and a == "AVOID":
                    df.at[idx, "action"] = "WATCH"
                    df.at[idx, "confidence"] = min(row["confidence"] + 0.12, 0.85)
                    df.at[idx, "reason"] = (
                        f"Low global trend but strong {MARKET_LABEL} demand — watch closely."
                    )
                elif b >= 1.4 and a == "WATCH":
                    df.at[idx, "action"] = "BUY"
                    df.at[idx, "confidence"] = min(row["confidence"] + 0.18, 0.96)
                    df.at[idx, "reason"] = (
                        f"High {MARKET_LABEL} market demand — prioritise purchase order."
                    )
                elif b <= 0.75 and a == "BUY":
                    df.at[idx, "action"] = "WATCH"
                    df.at[idx, "confidence"] = max(row["confidence"] - 0.15, 0.20)
                    df.at[idx, "reason"] = (
                        f"Globally rising but low {MARKET_LABEL} demand — reduce order size."
                    )
                elif b <= 0.75 and a == "WATCH":
                    df.at[idx, "action"] = "AVOID"
                    df.at[idx, "confidence"] = max(row["confidence"] - 0.10, 0.10)
                    df.at[idx, "reason"] = (
                        f"Stable globally but poor {MARKET_LABEL} demand — reduce stock."
                    )

        # ── Sort: BUY > WATCH > AVOID, then by peak_forecast desc ─────────
        action_order = {"BUY": 0, "WATCH": 1, "AVOID": 2}
        df["_order"] = df["action"].map(action_order)
        df = df.sort_values(["_order", peak_col], ascending=[True, False])
        df = df.drop(columns=["_order", "velocity", "cluster"], errors="ignore")

        # ── Top N ─────────────────────────────────────────────────────────
        df = df.head(top_n).reset_index(drop=True)
        df.insert(0, "rank", range(1, len(df) + 1))

        logger.info(
            "Generated %d recommendations for season='%s'", len(df), season
        )
        # ── Attach image URL, product URL and market boost ───────────────
        output_cols = ["rank", "silhouette", "action", "lifecycle", peak_col, "confidence", "reason"]
        if "image_url" not in df.columns:
            df["image_url"] = None
        output_cols.append("image_url")

        if "product_url" not in df.columns:
            df["product_url"] = None
        output_cols.append("product_url")

        if "market_boost" not in df.columns:
            df["market_boost"] = 1.0
        output_cols.append("market_boost")

        return df[output_cols].rename(columns={peak_col: "peak_forecast"})

    # ── Convenience ──────────────────────────────────────────────────────────

    def summary(self) -> dict[str, int]:
        """Return count of BUY / WATCH / AVOID across all silhouettes."""
        recs = self.recommend(top_n=999, season="all")
        return recs["action"].value_counts().to_dict()

    @classmethod
    def from_mock_data(cls, n_silhouettes: int = 10) -> "FootwearRecommender":
        """Factory that generates synthetic data for UI development / demos.

        Attempts to load real product images and links from
        ``data/raw/market_signals/silhouette_catalog.json`` (built by
        ``scripts/collect_shoe_catalog.py``).  Falls back to ``placehold.co``
        placeholders when the catalog is missing or a silhouette is not found.
        """
        import json
        from pathlib import Path

        rng = np.random.default_rng(42)
        silhouettes = [
            "sandal", "ankle_boot", "mule", "sneaker", "wedge",
            "heel", "loafer", "platform", "espadrille", "knee_boot",
            "oxford", "flat", "slide", "bootie", "over_knee_boot",
        ][:n_silhouettes]

        # Load real product catalog if available
        _catalog: dict = {}
        _catalog_path = (
            Path(__file__).resolve().parents[2]
            / "data" / "raw" / "market_signals" / "silhouette_catalog.json"
        )
        if _catalog_path.exists():
            try:
                _catalog = json.loads(_catalog_path.read_text(encoding="utf-8"))
                logger.info("Loaded real product catalog with %d entries.", len(_catalog))
            except Exception:
                _catalog = {}

        # Fallback placeholder colours
        _MOCK_COLOURS = {
            "sandal": "c8a97e", "ankle_boot": "3d2b1f", "mule": "d4a0a0",
            "sneaker": "6c8ebf", "wedge": "b5835a", "heel": "b03060",
            "loafer": "5a4a3a", "platform": "7b5ea7", "espadrille": "8fbc8f",
            "knee_boot": "2f4f4f", "oxford": "4a3728", "flat": "c09070",
            "slide": "e8c99a", "bootie": "6b4c3b", "over_knee_boot": "1c1c2e",
        }

        image_urls: list[str] = []
        product_urls: list[str | None] = []
        for s in silhouettes:
            entry = _catalog.get(s)
            if entry and entry.get("image_url"):
                image_urls.append(entry["image_url"])
                product_urls.append(entry.get("product_url"))
            else:
                colour = _MOCK_COLOURS.get(s, "888888")
                image_urls.append(
                    f"https://placehold.co/280x180/{colour}"
                    f"/ffffff?text={s.replace('_', '+').title()}&font=raleway"
                )
                product_urls.append(None)

        ranking = pd.DataFrame(
            {
                "silhouette": silhouettes,
                "peak_forecast": rng.uniform(20, 100, n_silhouettes).round(1),
                "avg_forecast": rng.uniform(10, 70, n_silhouettes).round(1),
                "peak_week": [
                    f"2026-W{rng.integers(1, 52):02d}" for _ in silhouettes
                ],
                "image_url": image_urls,
                "product_url": product_urls,
            }
        )

        labels = pd.Series(
            rng.integers(0, 3, n_silhouettes),
            index=silhouettes,
            name="cluster",
        )

        features = [f"feat_{i}" for i in range(5)]
        profile = pd.DataFrame(
            rng.uniform(0, 1, (3, 5)),
            index=[0, 1, 2],
            columns=features,
        )

        return cls(
            forecast_ranking=ranking,
            cluster_labels=labels,
            cluster_profile=profile,
        )
