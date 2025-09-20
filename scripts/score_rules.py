
import argparse, pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', type=str, default='artifacts/labels.csv')
    ap.add_argument('--out', type=str, default='artifacts/segment_campaign_suggestions.csv')
    args = ap.parse_args()

    df = pd.read_csv(args.labels)
    counts = df['cluster'].value_counts().rename('count').reset_index().rename(columns={'index':'cluster'})
    counts['priority'] = (counts['count'].rank(ascending=False) / counts['count'].shape[0]).round(2)
    counts.to_csv(args.out, index=False)
    print(f'Wrote {args.out}')

if __name__ == '__main__':
    main()
