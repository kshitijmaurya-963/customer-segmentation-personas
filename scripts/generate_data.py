
import argparse
import pandas as pd
from src.segmentation.data import generate_synthetic_transactions

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_customers', type=int, default=1200)
    ap.add_argument('--start', type=str, default='2023-01-01')
    ap.add_argument('--months', type=int, default=12)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', type=str, default='data/synthetic_customers.csv')
    args = ap.parse_args()

    tx, customers = generate_synthetic_transactions(args.n_customers, args.start, args.months, args.seed)
    tx.to_csv(args.out, index=False)
    customers.to_csv('data/synthetic_customers_lookup.csv', index=False)
    print(f'Wrote {args.out} with {len(tx):,} rows and customers lookup.')

if __name__ == '__main__':
    main()
