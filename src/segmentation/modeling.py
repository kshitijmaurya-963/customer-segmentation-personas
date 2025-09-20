
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.pipeline import Pipeline

def build_pipeline(use_pca=True, pca_var=0.9):
    steps = [('scaler', StandardScaler())]
    if use_pca:
        steps.append(('pca', PCA(n_components=pca_var, svd_solver='full')))
    return Pipeline(steps)

def _fit_kmeans(X, k, random_state=42):
    km = KMeans(n_clusters=k, n_init=15, random_state=random_state)
    labels = km.fit_predict(X)
    sil = silhouette_score(X, labels) if k > 1 else float('nan')
    return {'model': km, 'labels': labels, 'metric': sil, 'metric_name': 'silhouette'}

def _fit_gmm(X, k, random_state=42):
    gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=random_state, n_init=2)
    gmm.fit(X)
    labels = gmm.predict(X)
    bic = gmm.bic(X)
    return {'model': gmm, 'labels': labels, 'metric': -bic, 'metric_name': '-BIC'}

def select_k_and_fit(X, model='kmeans', k_min=2, k_max=8, random_state=42):
    results = []
    for k in range(k_min, k_max+1):
        if model == 'kmeans':
            res = _fit_kmeans(X, k, random_state)
        elif model == 'gmm':
            res = _fit_gmm(X, k, random_state)
        else:
            raise ValueError("model must be 'kmeans' or 'gmm'")
        res['k'] = k
        results.append(res)
    best = max(results, key=lambda r: r['metric'])
    return best, results

def compare_models(X, k_min=2, k_max=8, random_state=42):
    best_kmeans, kmeans_all = select_k_and_fit(X, 'kmeans', k_min, k_max, random_state)
    best_gmm, gmm_all = select_k_and_fit(X, 'gmm', k_min, k_max, random_state)

    choice = ('kmeans', best_kmeans) if best_kmeans['metric'] >= best_gmm['metric'] else ('gmm', best_gmm)

    def _summary(name, arr):
        return pd.DataFrame([{'model': name, 'k': a['k'], a['metric_name']: a['metric']} for a in arr])

    metrics_table = pd.concat([_summary('kmeans', kmeans_all), _summary('gmm', gmm_all)], ignore_index=True)
    return choice, metrics_table

def evaluate_stability(X, labels, model_name, k, n_boot=20, sample_frac=0.8, random_state=42):
    rng = np.random.default_rng(random_state)
    ari_scores = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), size=int(sample_frac*len(X)), replace=False)
        Xb = X[idx]
        if model_name == 'kmeans':
            fitb = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xb)
            lb = fitb.predict(Xb)
        else:
            fitb = GaussianMixture(n_components=k, covariance_type='full', random_state=42, n_init=2).fit(Xb)
            lb = fitb.predict(Xb)
        base_lb = labels[idx]
        ari_scores.append(adjusted_rand_score(base_lb, lb))
    return {
        'n_boot': n_boot,
        'sample_frac': sample_frac,
        'ARI_mean': float(np.mean(ari_scores)),
        'ARI_std': float(np.std(ari_scores)),
        'ARI_all': list(map(float, ari_scores)),
    }
