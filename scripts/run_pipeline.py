
import argparse, os, json
import pandas as pd
import numpy as np
from src.segmentation.features import build_customer_features
from src.segmentation.modeling import build_pipeline, compare_models, evaluate_stability

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=str, default='data/synthetic_customers.csv')
    ap.add_argument('--outdir', type=str, default='artifacts/')
    ap.add_argument('--use_pca', action='store_true')
    ap.add_argument('--kmin', type=int, default=2)
    ap.add_argument('--kmax', type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.input, parse_dates=['timestamp'])
    feats = build_customer_features(df)
    feats.to_parquet(os.path.join(args.outdir, 'features.parquet'), index=False)

    pipe = build_pipeline(use_pca=args.use_pca)
    X = pipe.fit_transform(feats.drop(columns=['customer_id']))

    (model_name, best), metrics_table = compare_models(X, k_min=args.kmin, k_max=args.kmax)

    labels = best['labels']
    pd.DataFrame({'customer_id': feats['customer_id'], 'cluster': labels}).to_csv(
        os.path.join(args.outdir, 'labels.csv'), index=False)

    metrics_table.to_csv(os.path.join(args.outdir, 'model_selection_metrics.csv'), index=False)

    stability = evaluate_stability(X, labels, model_name, best['k'])
    with open(os.path.join(args.outdir, 'stability.json'), 'w') as f:
        json.dump({'model': model_name, 'k': int(best['k']), 'stability': stability}, f, indent=2)

    print(f'Chosen: {model_name} with k={best["k"]}. Stability ARI={stability["ARI_mean"]:.3f} ± {stability["ARI_std"]:.3f}')
    print(f'Artifacts in {args.outdir}')

if __name__ == '__main__':
    main()
