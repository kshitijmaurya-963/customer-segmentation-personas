
# Customer Segmentation with Actionable Personas

**Goal:** Implement robust clustering on retail/marketing data (RFM + behavioral features), evaluate cluster stability, and produce marketer‑friendly personas with profiling dashboards. Includes automatic `k` selection, K‑Means vs. Gaussian Mixture comparison, segment scoring rules for campaigns, a small synthetic dataset generator, and a notebook‑to‑script promotion path.

> This repo is intentionally practical, a little scrappy in places, and realistic for a solo DS project.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/generate_data.py --n_customers 1500 --start 2023-01-01 --months 18
python scripts/run_pipeline.py --input data/synthetic_customers.csv --outdir artifacts/
python scripts/profile_segments.py --features artifacts/features.parquet --labels artifacts/labels.csv --outdir artifacts/
python scripts/score_rules.py --labels artifacts/labels.csv --out artifacts/segment_campaign_suggestions.csv

# Dashboard
streamlit run app/streamlit_app.py
```

Outputs land in `artifacts/` with cluster metrics, chosen `k`, stability report, and persona summaries.

## What it demonstrates
- RFM + behavioral features (AOV, repeat share, weekend ratio, category diversity, discount affinity, returns rate).
- Scaling → PCA → clustering (K‑Means / GMM) with **automatic k** (silhouette for K‑Means, BIC for GMM).
- Bootstrap stability (ARI mean/std).
- Persona naming heuristics + campaign suggestions.
- Notebook → script promotion path.
