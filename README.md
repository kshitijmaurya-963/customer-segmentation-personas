# Customer Segmentation with Actionable Personas

Customer segmentation is a classic marketing problem: **how can we group customers in a way that drives tailored campaigns and better business decisions?**  
This project implements an **end-to-end pipeline** for robust clustering, profiling, and persona creation using RFM + behavioral features.

---

## 🚀 Features

- **Synthetic Data Generator**: Create realistic retail transaction data with hidden personas.  
- **Feature Engineering**: RFM + behavioral metrics (discount affinity, returns, weekend ratio, etc.).  
- **Clustering Pipeline**: 
  - K-Means and Gaussian Mixture Models (GMM)  
  - Automatic *k* selection (Silhouette score, BIC)  
  - Optional PCA for dimensionality reduction  
- **Stability Analysis**: Bootstrap ARI to check cluster robustness.  
- **Persona Narratives**: Human-friendly summaries like “Discount Hunters” or “High Rollers.”  
- **Campaign Rulebook**: Simple scoring rules to connect segments to actionable campaigns.  
- **Streamlit Dashboard**: Interactive visualization of clusters and personas.  
- **Notebook → Script Path**: Start in Jupyter for EDA, move to scripts for production.

---

## 📂 Project Structure
```
customer-segmentation-personas/
│
├── app/ # Streamlit dashboard
│ └── streamlit_app.py
│
├── data/ # Synthetic or input data
│
├── artifacts/ # Outputs (features, labels, profiles, rules)
│
├── notebooks/ # Exploratory analysis
│ └── 01_explore_and_pipeline.ipynb
│
├── scripts/ # CLI scripts for pipeline steps
│ ├── generate_data.py
│ ├── run_pipeline.py
│ ├── profile_segments.py
│ └── score_rules.py
│
├── src/ # Core package
│ └── segmentation/
│ ├── data.py
│ ├── features.py
│ ├── modeling.py
│ └── personas.py
│
├── tests/ # Basic smoke tests
│ └── test_smoke.py
│
├── README.md
├── requirements.txt
```
---

## ⚡ Quickstart

### 1. Clone and install
    ```bash
    git clone https://github.com/<your-username>/customer-segmentation-personas.git
    cd customer-segmentation-personas
    pip install -r requirements.txt
### 2. Generate synthetic data
    ```bash
    python -m scripts.generate_data --n_customers 1500 --start 2023-01-01 --months 18
### 3. Run segmentation pipeline
    ```bash
    python -m scripts.run_pipeline --input data/synthetic_customers.csv --outdir artifacts/
### 4. Profile segments
    ```bash
    python -m scripts.profile_segments --features artifacts/features.parquet --labels artifacts/labels.csv --outdir artifacts/
### 5. Score campaign rules
    ```bash
    python -m scripts.score_rules --labels artifacts/labels.csv --out artifacts/segment_campaign_suggestions.csv
### 6. Launch dashboard
    ```bash
    streamlit run app/streamlit_app.py

--- 

📊 Example Personas
- High Rollers: Spend big, low discount sensitivity, broad category interest.
- Discount Hunters: Frequent purchases, highly sensitive to promotions.
- Weekend Warriors: Buy mostly on weekends, often in specific categories.
- Loyal Niche Buyers: Consistent purchases but in narrow categories.

---

## The project demonstrates
- RFM + behavioral features (AOV, repeat share, weekend ratio, category diversity, discount affinity, returns rate).
- Scaling → PCA → clustering (K‑Means / GMM) with **automatic k** (silhouette for K‑Means, BIC for GMM).
- Bootstrap stability (ARI mean/std).
- Persona naming heuristics + campaign suggestions.
- Notebook → script promotion path.
  
---

📌 Future Improvements

- Integrate real datasets (e.g., UCI Online Retail).
- Experiment with deep embeddings (autoencoders) for feature learning.
- Add automated report generation (PDF/HTML).

---
