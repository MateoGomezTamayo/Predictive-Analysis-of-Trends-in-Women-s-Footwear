# 👠 Footwear Trend Recommender

> **Predictive Analysis of Trends in Women's Footwear**  
> Intelligent inventory recommendations powered by K-Means Clustering · Prophet Forecasting · IBM Data Science Methodology

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Dash](https://img.shields.io/badge/Dash-4.1-informational?logo=plotly&logoColor=white)
![Prophet](https://img.shields.io/badge/Prophet-forecasting-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-clustering-f89939?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

A hybrid analytical data science system that unifies internal retail inventory data with real-world market signals to forecast which women's footwear silhouettes will be in highest demand — broken down by market (Colombia, México, Brasil, USA, Global).

The system combines:
- **K-Means clustering** to classify silhouette lifecycle stages (Rising / Stable / Declining)
- **Prophet time-series forecasting** to predict weekly demand peaks per silhouette
- **Real Shopify product data** (Steve Madden, ALDO, Dolce Vita, Public Desire) for 15 silhouette categories
- An **interactive Dash recommendation dashboard** with market-specific filters

### Key capabilities
- BUY / WATCH / AVOID action recommendations per silhouette
- 🇨🇴 Colombia market demand filter with localized demand multipliers
- Real shoe product photos + direct "Ver Producto" links from public Shopify stores
- Confidence scores, forecast charts, and KPI scorecards

---

## Business KPIs

| KPI | Target |
|---|---|
| Trend Forecast Accuracy | > 80% match on top-5 silhouettes |
| Dead Stock Reduction | ≥ 15% in first cycle |
| Lead Time Advantage | 3–4 weeks before local demand peak |

---

## Dashboard — Recommendation App

```bash
python app.py
# → Open http://127.0.0.1:8050
```

The interactive dashboard includes:

| Panel | Description |
|---|---|
| 🏆 Top Picks | Hero cards for the top 3 BUY silhouettes with real shoe photos and direct product links |
| 📋 Full ranking | All silhouettes with BUY / WATCH / AVOID labels, demand badges, and "Ver Producto ↗" buttons |
| 📊 Ranking chart | Bar chart sorted by forecasted peak demand |
| 🔮 Forecast chart | Weekly Prophet forecast curve per silhouette |
| 📈 KPI scorecard | Business metrics table |

### Filters

| Filter | Options |
|---|---|
| Season | All · Spring/Summer · Fall/Winter |
| Market / País | 🌎 Global · 🇨🇴 Colombia · 🇲🇽 México · 🇧🇷 Brasil · 🇺🇸 USA |
| Top N | 3 – 15 silhouettes |

When **Colombia** is selected, demand multipliers re-rank silhouettes to reflect local buying behaviour (heels, platforms, mules and sandals rank highest). Each card shows an **Alta demanda / Demanda media / Baja demanda** badge.

---

## Business KPIs

| KPI | Target |
|---|---|
| Trend Forecast Accuracy | > 80% match on top-5 silhouettes |
| Dead Stock Reduction | ≥ 15% in first cycle |
| Lead Time Advantage | 3–4 weeks before local demand peak |

---

## IBM / John Rollins Methodology — 10 Phases

| # | Phase | Notebook |
|---|---|---|
| 1 | Business Understanding | `notebooks/01_business_understanding.ipynb` |
| 2 | Analytic Approach | `notebooks/02_analytic_approach.ipynb` |
| 3 | Data Requirements | `notebooks/03_data_requirements.ipynb` |
| 4 | Data Collection | `notebooks/04_data_collection.ipynb` |
| 5 | Data Understanding & EDA | `notebooks/05_data_understanding.ipynb` |
| 6 | Data Preparation | `notebooks/06_data_preparation.ipynb` |
| 7 | Modeling | `notebooks/07_modeling.ipynb` |
| 8 | Evaluation | `notebooks/08_evaluation.ipynb` |
| 9 | Deployment | `notebooks/09_deployment.ipynb` |
| 10 | Feedback & Retraining | `notebooks/10_feedback.ipynb` |

---

## Tech Stack

| Layer | Libraries |
|---|---|
| Data wrangling | `pandas`, `numpy` |
| Forecasting | `prophet` |
| Clustering | `scikit-learn` (K-Means), `umap-learn`, `hdbscan` |
| Deep learning | `tensorflow`, `keras` (LSTM) |
| Dashboard | `dash`, `plotly` |
| Data collection | `pytrends`, `requests`, `beautifulsoup4` |
| NLP | `nltk`, `spacy` |
| Product catalog | Public Shopify `/products.json` API (Steve Madden, ALDO, Dolce Vita, Public Desire) |

---

## Project Structure

```
├── app.py                      # Dashboard entry point
├── config/                     # YAML configuration files
├── data/
│   ├── raw/
│   │   ├── intent_signals/     # Google Trends / Pinterest
│   │   ├── market_signals/     # Shopify product catalog (silhouette_catalog.json)
│   │   └── retail_reality/     # Internal POS data
│   ├── processed/
│   └── external/               # Kaggle datasets
├── notebooks/                  # One notebook per methodology phase (01→10)
├── scripts/
│   ├── collect_shoe_catalog.py # Builds real product image+link catalog from Shopify
│   └── test_stores.py          # Verifies Shopify store availability
├── src/
│   ├── data/                   # Ingestion & ShopifyCollector
│   ├── features/               # Feature engineering pipeline
│   ├── models/                 # FootwearRecommender + FootwearClusterer
│   └── visualization/          # Dash recommendation app
├── reports/figures/            # Generated charts
├── requirements.txt
└── tests/
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/footwear-trend-recommender.git
cd footwear-trend-recommender

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Collect real shoe product catalog
python scripts/collect_shoe_catalog.py

# 5. Run the recommendation dashboard
python app.py
# → http://127.0.0.1:8050
```

---

## Data Sources

| Layer | Source | Key Variables |
|---|---|---|
| Intent Signals | Google Trends (`pytrends`) | Weekly search volume, growth rate |
| Market Signals | Public Shopify stores | Product images, titles, tags, handles |
| Retail Reality | Internal POS system | Daily SKU transactions, margins, returns |

---

## Supported Silhouettes (15)

`sandal` · `ankle_boot` · `mule` · `sneaker` · `wedge` · `heel` · `loafer` · `platform` · `espadrille` · `knee_boot` · `oxford` · `flat` · `slide` · `bootie` · `over_knee_boot`

---

## License

MIT © 2026 — Institución Universitaria Salazar y Herrera
