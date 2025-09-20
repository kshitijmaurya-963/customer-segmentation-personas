
import pandas as pd
from src.segmentation.data import generate_synthetic_transactions
from src.segmentation.features import build_customer_features
from src.segmentation.modeling import build_pipeline, compare_models

def test_end_to_end_smoke():
    tx, _ = generate_synthetic_transactions(n_customers=120, months=6, seed=1)
    feats = build_customer_features(tx)
    X = build_pipeline().fit_transform(feats.drop(columns=['customer_id']))
    (name, best), metrics = compare_models(X, k_min=2, k_max=4)
    assert best['k'] in [2,3,4]
    assert 'model' in metrics.columns
