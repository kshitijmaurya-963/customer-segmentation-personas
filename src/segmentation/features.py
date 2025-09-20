
from __future__ import annotations
import numpy as np
import pandas as pd

def _rfm(transactions: pd.DataFrame, asof_date=None):
    df = transactions.copy()
    if asof_date is None:
        asof_date = df['timestamp'].max() + pd.Timedelta(days=1)

    recency = df.groupby('customer_id')['timestamp'].max().rsub(asof_date).dt.days.rename('recency')
    frequency = df.groupby('customer_id')['timestamp'].nunique().rename('frequency')
    monetary = df.groupby('customer_id')['amount'].sum().rename('monetary')

    rfm = pd.concat([recency, frequency, monetary], axis=1).reset_index()
    return rfm

def _behavioral(transactions: pd.DataFrame):
    g = transactions.groupby('customer_id')
    aov = (g['amount'].sum() / g.size()).rename('avg_order_value')
    repeat_share = (g['timestamp'].nunique() / g.size()).rename('repeat_share')
    weekend_ratio = g['weekend'].mean().rename('weekend_ratio')
    discount_affinity = g['discount_applied'].mean().rename('discount_affinity')
    returns_rate = g['returned'].mean().rename('returns_rate')
    category_diversity = g['category'].nunique().rename('category_diversity')

    bhv = pd.concat([aov, repeat_share, weekend_ratio, discount_affinity, returns_rate, category_diversity], axis=1).reset_index()
    return bhv

def build_customer_features(transactions: pd.DataFrame, asof_date=None):
    rfm = _rfm(transactions, asof_date=asof_date)
    bhv = _behavioral(transactions)
    feats = rfm.merge(bhv, on='customer_id', how='left').fillna(0)
    for c in ['recency','frequency','monetary']:
        feats[c] = feats[c].astype(float)
    return feats
