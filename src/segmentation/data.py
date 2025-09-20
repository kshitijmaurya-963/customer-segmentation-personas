
from __future__ import annotations
import numpy as np
import pandas as pd
from numpy.random import default_rng

def _random_date_series(rng, start_ts, months, lam):
    days = int(months * 30.4)
    t = 0
    times = []
    while t < days:
        t += rng.poisson(lam=lam) + 1
        if t < days:
            times.append(start_ts + pd.Timedelta(days=int(t)))
    return pd.to_datetime(times)

def generate_synthetic_transactions(n_customers=1200, start='2023-01-01', months=12, seed=42):
    rng = default_rng(seed)
    start_ts = pd.to_datetime(start)

    personas = [
        ('VIP Loyal',         0.8, 120, 30, 0.10, 0.03, [0.3,0.3,0.2,0.2]),
        ('Bargain Hunter',    0.4,  60, 20, 0.65, 0.06, [0.2,0.5,0.2,0.1]),
        ('At Risk',           0.2,  90, 35, 0.25, 0.08, [0.25,0.25,0.25,0.25]),
        ('New/Infrequent',    0.1,  70, 25, 0.35, 0.04, [0.4,0.2,0.2,0.2]),
        ('Weekend Warriors',  0.35, 80, 25, 0.20, 0.05, [0.2,0.2,0.4,0.2]),
    ]

    cust_ids = np.arange(1, n_customers+1)
    cust_persona = rng.integers(0, len(personas), size=n_customers)

    rows = []
    for cid, pidx in zip(cust_ids, cust_persona):
        name, freq_scale, mu, sigma, disc_p, ret_p, cat_pref = personas[pidx]
        lam = max(1, int(10 - 8*freq_scale))
        purchase_dates = _random_date_series(rng, start_ts, months, lam)
        if len(purchase_dates) == 0 and rng.random() < 0.3:
            purchase_dates = pd.to_datetime([start_ts + pd.Timedelta(days=int(rng.integers(0, months*30)))])

        for dt in purchase_dates:
            n_items = int(max(1, rng.normal(2, 1)))
            for _ in range(n_items):
                amount = max(5, rng.normal(mu, sigma))
                discount = (rng.random() < disc_p)
                returned = (rng.random() < ret_p)
                weekend = int(dt.weekday() >= 5)
                category = rng.choice(['A','B','C','D'], p=cat_pref)
                rows.append({
                    'customer_id': int(cid),
                    'timestamp': dt,
                    'amount': round(float(amount),2),
                    'discount_applied': int(discount),
                    'returned': int(returned),
                    'weekend': weekend,
                    'category': category
                })

    tx = pd.DataFrame(rows).sort_values(['customer_id','timestamp']).reset_index(drop=True)
    customers = pd.DataFrame({'customer_id': cust_ids, 'latent_persona': [personas[i][0] for i in cust_persona]})
    return tx, customers
