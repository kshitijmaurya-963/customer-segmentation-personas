
from __future__ import annotations
import numpy as np
import pandas as pd

def name_segments(features: pd.DataFrame, labels: np.ndarray):
    df = features.copy()
    df['cluster'] = labels
    prof = df.groupby('cluster').agg({
        'recency':'mean',
        'frequency':'mean',
        'monetary':'mean',
        'avg_order_value':'mean',
        'discount_affinity':'mean',
        'returns_rate':'mean'
    })
    names = {}
    for k, row in prof.iterrows():
        if row['frequency'] > prof['frequency'].median() and row['monetary'] > prof['monetary'].median():
            names[k] = 'VIP Loyal'
        elif row['discount_affinity'] > prof['discount_affinity'].quantile(0.7):
            names[k] = 'Bargain Hunters'
        elif row['recency'] > prof['recency'].quantile(0.7):
            names[k] = 'At Risk'
        elif row['avg_order_value'] < prof['avg_order_value'].median():
            names[k] = 'Budget Regulars'
        else:
            names[k] = 'Steady Shoppers'
    return names

def make_persona_table(features: pd.DataFrame, labels: np.ndarray, names: dict[int,str] | None = None):
    df = features.copy()
    df['cluster'] = labels
    summary = df.groupby('cluster').agg([('mean','mean'), ('median','median')]).round(2)
    summary.columns = ['_'.join(col) for col in summary.columns]
    sizes = df['cluster'].value_counts().sort_index().rename('size')
    out = summary.merge(sizes, left_index=True, right_index=True)
    if names:
        out['persona_name'] = out.index.map(names.get)
    return out.reset_index().rename(columns={'index':'cluster'})

def segment_rules(names: dict[int,str]):
    rules = []
    for cid, nm in names.items():
        if nm == 'VIP Loyal':
            act = 'Exclusive early access & high-touch retention'
        elif nm == 'Bargain Hunters':
            act = 'Targeted promos; highlight % savings and bundles'
        elif nm == 'At Risk':
            act = 'Win-back series with time-limited incentive'
        elif nm == 'Budget Regulars':
            act = 'Cross-sell essentials; free shipping thresholds'
        else:
            act = 'Occasional new arrivals; loyalty nudges'
        rules.append({'cluster': cid, 'persona': nm, 'campaign_suggestion': act})
    return pd.DataFrame(rules)
