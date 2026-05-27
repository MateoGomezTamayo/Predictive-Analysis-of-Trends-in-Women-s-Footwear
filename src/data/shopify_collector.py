"""
shopify_collector.py
--------------------
Market Signals Layer — Phase 4: Data Collection

Fetches product catalogues from public Shopify /products.json endpoints of
competitor stores and saves raw JSON + structured Parquet files under
data/raw/market_signals/.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_ENDPOINT_TEMPLATE = "https://{store}/products.json"


class ShopifyCollector:
    """Collect product data from public Shopify store endpoints.

    Parameters
    ----------
    stores:
        List of Shopify store domains (e.g. ``["store.myshopify.com"]``).
    page_size:
        Number of products per page (Shopify max: 250).
    request_timeout:
        HTTP request timeout in seconds.
    retry_attempts:
        Number of retries on transient HTTP errors.
    retry_backoff:
        Multiplicative backoff factor between retries.
    output_dir:
        Directory where raw files will be saved.
    """

    def __init__(
        self,
        stores: list[str],
        page_size: int = 250,
        request_timeout: int = 30,
        retry_attempts: int = 3,
        retry_backoff: float = 2.0,
        output_dir: str | Path = "data/raw/market_signals",
    ) -> None:
        self.stores = stores
        self.page_size = page_size
        self.request_timeout = request_timeout
        self.retry_attempts = retry_attempts
        self.retry_backoff = retry_backoff
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ─────────────────────────────────────────────────────────────

    def collect_all(self) -> pd.DataFrame:
        """Collect products from all configured stores.

        Returns
        -------
        pd.DataFrame
            Unified catalogue with one row per product variant.
        """
        frames: list[pd.DataFrame] = []
        for store in self.stores:
            logger.info("Collecting products from: %s", store)
            products = self._paginate_store(store)
            if products:
                df = self._normalise(products, store)
                frames.append(df)
                self._save_raw_json(products, store)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def collect_and_save(self, filename: str = "shopify_products.parquet") -> Path:
        """Collect all stores and persist to Parquet."""
        df = self.collect_all()
        out_path = self.output_dir / filename
        if not df.empty:
            df.to_parquet(out_path, index=False)
            logger.info("Saved %d product rows → %s", len(df), out_path)
        return out_path

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _paginate_store(self, store: str) -> list[dict]:
        products: list[dict] = []
        page = 1
        while True:
            url = _ENDPOINT_TEMPLATE.format(store=store)
            params = {"limit": self.page_size, "page": page}
            data = self._get_with_retry(url, params)
            if data is None:
                break
            batch = data.get("products", [])
            if not batch:
                break
            products.extend(batch)
            if len(batch) < self.page_size:
                break
            page += 1
        logger.info("Retrieved %d products from %s", len(products), store)
        return products

    def _get_with_retry(self, url: str, params: dict) -> dict | None:
        delay = 1.0
        for attempt in range(1, self.retry_attempts + 1):
            try:
                response = requests.get(
                    url, params=params, timeout=self.request_timeout
                )
                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                logger.warning(
                    "Attempt %d/%d failed for %s: %s",
                    attempt,
                    self.retry_attempts,
                    url,
                    exc,
                )
                if attempt < self.retry_attempts:
                    time.sleep(delay)
                    delay *= self.retry_backoff
        return None

    def _normalise(self, products: list[dict], store: str) -> pd.DataFrame:
        rows = []
        for product in products:
            # ── Extract product image URLs ─────────────────────────────
            images: list[dict] = product.get("images", [])
            featured_image: dict | None = product.get("image") or (images[0] if images else None)
            featured_image_url: str | None = (
                featured_image.get("src") if featured_image else None
            )
            all_image_urls: list[str] = [img["src"] for img in images if img.get("src")]

            base = {
                "store": store,
                "product_id": product.get("id"),
                "title": product.get("title"),
                "product_type": product.get("product_type"),
                "tags": product.get("tags", ""),
                "vendor": product.get("vendor"),
                "created_at": product.get("created_at"),
                "updated_at": product.get("updated_at"),
                # ── Image fields ──────────────────────────────────────
                "featured_image_url": featured_image_url,
                "image_count": len(all_image_urls),
                "all_image_urls": "|".join(all_image_urls),  # pipe-separated for Parquet
            }
            for variant in product.get("variants", [{}]):
                # Prefer variant image if available, fall back to product image
                variant_image_id = variant.get("image_id")
                variant_image_url = next(
                    (
                        img["src"]
                        for img in images
                        if img.get("id") == variant_image_id
                    ),
                    featured_image_url,
                )
                row = {
                    **base,
                    "variant_id": variant.get("id"),
                    "sku": variant.get("sku"),
                    "price": variant.get("price"),
                    "compare_at_price": variant.get("compare_at_price"),
                    "available": variant.get("available"),
                    "inventory_quantity": variant.get("inventory_quantity"),
                    "option1": variant.get("option1"),
                    "option2": variant.get("option2"),
                    "option3": variant.get("option3"),
                    "variant_image_url": variant_image_url,
                }
                rows.append(row)
        return pd.DataFrame(rows)

    def _save_raw_json(self, products: list[dict], store: str) -> None:
        safe_name = store.replace(".", "_").replace("/", "_")
        path = self.output_dir / f"{safe_name}_raw.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(products, f, ensure_ascii=False, indent=2)
        logger.debug("Raw JSON saved → %s", path)
