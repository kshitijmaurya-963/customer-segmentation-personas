
import streamlit as st
import pandas as pd
import json
from pathlib import Path

st.set_page_config(page_title='Customer Segmentation Personas', layout='wide')
st.title('Customer Segmentation — Personas & Profiling')

artifacts_dir = Path('artifacts')
feat_path = artifacts_dir / 'features.parquet'
labels_path = artifacts_dir / 'labels.csv'
persona_path = artifacts_dir / 'persona_summary.csv'
rules_path = artifacts_dir / 'segment_rules.csv'
stability_path = artifacts_dir / 'stability.json'
metrics_path = artifacts_dir / 'model_selection_metrics.csv'

if not feat_path.exists():
    st.info('Run the pipeline first: `python scripts/run_pipeline.py --input data/synthetic_customers.csv --outdir artifacts/`')
else:
    feats = pd.read_parquet(feat_path)
    st.sidebar.header('Data Preview')
    st.sidebar.dataframe(feats.head(20))

    if labels_path.exists():
        labels = pd.read_csv(labels_path)
        st.sidebar.write('Cluster counts')
        st.sidebar.bar_chart(labels['cluster'].value_counts().sort_index())

    if metrics_path.exists():
        st.subheader('Model Selection Metrics')
        st.dataframe(pd.read_csv(metrics_path))

    if stability_path.exists():
        st.subheader('Stability (Bootstrap ARI)')
        st.json(json.load(open(stability_path)))

    if persona_path.exists():
        st.subheader('Persona Summary')
        st.dataframe(pd.read_csv(persona_path))

    if rules_path.exists():
        st.subheader('Segment Rules (Campaign Suggestions)')
        st.dataframe(pd.read_csv(rules_path))
