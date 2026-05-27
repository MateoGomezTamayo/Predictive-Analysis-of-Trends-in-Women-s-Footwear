"""
text_normalizer.py
------------------
Phase 6: Data Preparation

Maps raw style labels (Spanish/English, multi-variant) to a single
canonical silhouette token. For example, both "zueco" (local POS) and
"mule" (Shopify) resolve to the token ``mule``.
"""
from __future__ import annotations

import re
import unicodedata
import logging

import pandas as pd
from unidecode import unidecode

logger = logging.getLogger(__name__)


def remove_accents(text: str) -> str:
    """Strip diacritics and return ASCII-safe lowercase string."""
    return unidecode(text).lower().strip()


def _build_regex_map(raw_map: dict[str, str]) -> list[tuple[re.Pattern, str]]:
    """Compile silhouette map keys to regex patterns (longest-match first)."""
    sorted_keys = sorted(raw_map.keys(), key=len, reverse=True)
    return [(re.compile(rf"\b{re.escape(k)}\b"), v) for k in sorted_keys]


class StyleNormalizer:
    """Normalise raw footwear style strings to canonical silhouette tokens.

    Parameters
    ----------
    silhouette_map:
        Dictionary mapping raw labels (lowercase, no accents) to canonical
        tokens. Loaded from ``config.yaml`` by default.
    """

    def __init__(self, silhouette_map: dict[str, str]) -> None:
        normalised_map = {remove_accents(k): v for k, v in silhouette_map.items()}
        self._regex_map = _build_regex_map(normalised_map)
        self._raw_map = normalised_map

    # ── Public API ─────────────────────────────────────────────────────────────

    def normalise(self, text: str) -> str:
        """Return the canonical silhouette token for *text*, or ``"unknown"``."""
        if not isinstance(text, str) or not text.strip():
            return "unknown"
        clean = remove_accents(text)
        for pattern, token in self._regex_map:
            if pattern.search(clean):
                return token
        return "unknown"

    def normalise_series(self, series: pd.Series) -> pd.Series:
        """Vectorised normalisation over a pandas Series."""
        return series.map(self.normalise)

    def normalise_tags(self, tags_string: str, separator: str = ",") -> list[str]:
        """Normalise a comma-separated tags string and return unique tokens."""
        tags = [t.strip() for t in tags_string.split(separator) if t.strip()]
        tokens = list({self.normalise(t) for t in tags} - {"unknown"})
        return tokens


class SKUAttributeExtractor:
    """Extract structured attributes from raw product titles or SKU strings.

    Attempts to identify heel height, toe type, material and colour from
    unstructured text using simple regex heuristics.
    """

    _HEEL_PATTERN = re.compile(
        r"(\d+(?:[.,]\d+)?)\s*(?:cm|centimetros?|heel)", re.IGNORECASE
    )
    _TOE_KEYWORDS = {
        "punta cuadrada": "square_toe",
        "square toe": "square_toe",
        "punta fina": "pointed_toe",
        "pointed toe": "pointed_toe",
        "punta redonda": "round_toe",
        "round toe": "round_toe",
        "peep toe": "peep_toe",
    }
    _MATERIAL_KEYWORDS = {
        "charol": "patent_leather",
        "patent": "patent_leather",
        "cuero": "leather",
        "leather": "leather",
        "tejido": "fabric",
        "fabric": "fabric",
        "gamuza": "suede",
        "suede": "suede",
        "pvc": "pvc",
        "transparente": "pvc",
    }

    def extract(self, text: str) -> dict[str, str | float | None]:
        """Return a dict of extracted attributes from *text*."""
        clean = remove_accents(text) if isinstance(text, str) else ""
        return {
            "heel_cm": self._extract_heel(clean),
            "toe_type": self._match_keywords(clean, self._TOE_KEYWORDS),
            "material": self._match_keywords(clean, self._MATERIAL_KEYWORDS),
        }

    def extract_dataframe(self, series: pd.Series) -> pd.DataFrame:
        """Apply extraction to a Series and return a DataFrame of attributes."""
        records = series.map(self.extract).tolist()
        return pd.DataFrame(records, index=series.index)

    def _extract_heel(self, text: str) -> float | None:
        match = self._HEEL_PATTERN.search(text)
        if match:
            try:
                return float(match.group(1).replace(",", "."))
            except ValueError:
                return None
        return None

    def _match_keywords(self, text: str, keyword_map: dict[str, str]) -> str | None:
        for raw, canonical in keyword_map.items():
            if remove_accents(raw) in text:
                return canonical
        return None
