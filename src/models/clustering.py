"""
clustering.py
-------------
Phase 7: Modeling — Segmentation

K-Means clustering to group footwear products by design attribute
similarities and click patterns. Uses the Elbow Method + Silhouette Score
to determine the optimal number of clusters k.
"""
from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class FootwearClusterer:
    """K-Means segmentation of footwear products.

    Parameters
    ----------
    k_range:
        Tuple (min_k, max_k) for grid search over number of clusters.
    random_state:
        Seed for reproducibility.
    """

    def __init__(
        self,
        k_range: tuple[int, int] = (3, 12),
        random_state: int = 42,
    ) -> None:
        self.k_range = k_range
        self.random_state = random_state
        self._scaler = StandardScaler()
        self.model_: KMeans | None = None
        self.optimal_k_: int | None = None
        self.inertias_: list[float] = []
        self.silhouette_scores_: list[float] = []

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit(self, X: pd.DataFrame | np.ndarray) -> "FootwearClusterer":
        """Fit K-Means after grid-searching for the optimal k.

        The optimal k is selected by the highest average silhouette score.
        """
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        X_scaled = self._scaler.fit_transform(X_arr)

        best_k, best_score = self.k_range[0], -1.0
        for k in range(self.k_range[0], self.k_range[1] + 1):
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init="auto")
            labels = km.fit_predict(X_scaled)
            inertia = float(km.inertia_)
            sil = float(silhouette_score(X_scaled, labels))
            self.inertias_.append(inertia)
            self.silhouette_scores_.append(sil)
            logger.info("k=%d  inertia=%.2f  silhouette=%.4f", k, inertia, sil)
            if sil > best_score:
                best_score = sil
                best_k = k
                best_model = km

        self.optimal_k_ = best_k
        self.model_ = best_model
        logger.info("Selected k=%d (silhouette=%.4f)", best_k, best_score)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Assign cluster labels to new observations."""
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict().")
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        X_scaled = self._scaler.transform(X_arr)
        return self.model_.predict(X_scaled)

    def fit_predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.predict(X)

    def cluster_profile(
        self, X: pd.DataFrame, labels: np.ndarray
    ) -> pd.DataFrame:
        """Return the mean feature values per cluster as a profile table."""
        df = X.copy()
        df["cluster"] = labels
        return df.groupby("cluster").mean().round(3)

    # ── Persistence ────────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self._scaler, "model": self.model_}, out)
        logger.info("Clusterer saved → %s", out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "FootwearClusterer":
        obj = joblib.load(path)
        instance = cls.__new__(cls)
        instance._scaler = obj["scaler"]
        instance.model_ = obj["model"]
        instance.optimal_k_ = instance.model_.n_clusters if instance.model_ else None
        instance.inertias_ = []
        instance.silhouette_scores_ = []
        return instance
