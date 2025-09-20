
import argparse, os, json
import pandas as pd
from src.segmentation.persona import make_persona_table, name_segments, segment_rules

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', type=str, default='artifacts/features.parquet')
    ap.add_argument('--labels', type=str, default='artifacts/labels.csv')
    ap.add_argument('--outdir', type=str, default='artifacts/')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    feats = pd.read_parquet(args.features)
    labels = pd.read_csv(args.labels)['cluster'].values
    names = name_segments(feats, labels)
    persona = make_persona_table(feats, labels, names)
    persona.to_csv(os.path.join(args.outdir, 'persona_summary.csv'), index=False)

    rules = segment_rules(names)
    rules.to_csv(os.path.join(args.outdir, 'segment_rules.csv'), index=False)

    with open(os.path.join(args.outdir, 'cluster_names.json'), 'w') as f:
        json.dump({int(k): v for k,v in names.items()}, f, indent=2)

    print('Wrote persona_summary.csv, segment_rules.csv, cluster_names.json')

if __name__ == '__main__':
    main()
