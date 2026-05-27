"""
collect_shoe_catalog.py
-----------------------
One-time script to pull a real shoe catalog from public Shopify stores,
map each product to a silhouette, and save one representative image + link
per silhouette to data/raw/market_signals/silhouette_catalog.json.

Run:
    python scripts/collect_shoe_catalog.py
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "market_signals" / "silhouette_catalog.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

STORES = [
    "stevemadden.com",
    "aldoshoes.com",
    "dolcevita.com",
    "byfarshoes.com",
    "sperry.com",
    "naturalizer.com",
    "vince.com",
    "kurtgeiger.com",
    "publicdesire.com",
]

# Keywords that map product titles/tags → silhouette token
SILHOUETTE_KEYWORDS: dict[str, list[str]] = {
    "heel":          ["pump", "heel", "stiletto", "kitten", "court shoe"],
    "sandal":        ["sandal", "strappy", "gladiator"],
    "ankle_boot":    ["ankle boot", "ankle-boot", "chelsea"],
    "sneaker":       ["sneaker", "trainer", "athletic", "runner"],
    "mule":          ["mule", "clog", "backless mule"],
    "wedge":         ["wedge"],
    "loafer":        ["loafer", "penny loafer", "horsebit"],
    "platform":      ["platform"],
    "flat":          ["ballet flat", "ballerina", "flat shoe"],
    "oxford":        ["oxford", "brogue", "derby"],
    "knee_boot":     ["knee boot", "knee-boot", "tall boot", "knee high"],
    "espadrille":    ["espadrille", "jute sole", "rope sole"],
    "slide":         ["slide sandal", "slide shoe", "slip on sandal", "pool slide"],
    "bootie":        ["bootie", "ankle bootie", "block heel bootie", "western bootie"],
    "over_knee_boot": ["over-the-knee", "over the knee", "thigh high boot", "otk boot"],
}


def _classify(title: str, tags: str | list) -> str | None:
    if isinstance(tags, list):
        tags = " ".join(tags)
    text = (title + " " + tags).lower()
    # Remove accents / punctuation for matching
    text = re.sub(r"[^\w\s]", " ", text)
    for silhouette, keywords in SILHOUETTE_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                return silhouette
    return None


def _fetch_products(store: str, pages: int = 4) -> list[dict]:
    products = []
    for page in range(1, pages + 1):
        try:
            r = requests.get(
                f"https://{store}/products.json",
                params={"limit": 250, "page": page},
                timeout=15,
            )
            if r.status_code != 200:
                break
            batch = r.json().get("products", [])
            if not batch:
                break
            products.extend(batch)
            print(f"  {store} page {page}: +{len(batch)} products")
            time.sleep(0.5)
        except Exception as exc:
            print(f"  {store} page {page} error: {exc}")
            break
    return products


def build_catalog(existing: dict[str, dict] | None = None) -> dict[str, dict]:
    catalog: dict[str, dict] = dict(existing or {})

    for store in STORES:
        print(f"\nCollecting from {store}...")
        products = _fetch_products(store, pages=4)

        for p in products:
            imgs = p.get("images", [])
            if not imgs:
                continue
            title = p.get("title", "")
            tags  = p.get("tags", "")
            silhouette = _classify(title, tags)
            if not silhouette:
                continue
            if silhouette in catalog:
                continue  # already have one for this silhouette

            img_url  = imgs[0]["src"]
            handle   = p.get("handle", "")
            product_url = f"https://{store}/products/{handle}"
            catalog[silhouette] = {
                "silhouette":   silhouette,
                "title":        title,
                "store":        store,
                "image_url":    img_url,
                "product_url":  product_url,
            }
            print(f"  ✓ {silhouette:18s} → {title[:50]}")

        if len(catalog) == len(SILHOUETTE_KEYWORDS):
            print("\nAll silhouettes covered — stopping early.")
            break

    return catalog


if __name__ == "__main__":
    print("Building silhouette product catalog from public Shopify stores...\n")

    # Load existing catalog so we don't re-fetch already-found silhouettes
    existing: dict[str, dict] = {}
    if OUT.exists():
        existing = json.loads(OUT.read_text(encoding="utf-8"))
        print(f"Loaded existing catalog with {len(existing)} entries.\n")

    catalog = build_catalog(existing)

    OUT.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(catalog)} silhouettes → {OUT}")

    missing = set(SILHOUETTE_KEYWORDS) - set(catalog)
    if missing:
        print(f"Missing silhouettes: {missing}")
