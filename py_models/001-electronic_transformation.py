import argparse
import csv

import pandas as pd

from py_models.electronic_transformer import electronic_transformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str, default=None)
    options = parser.parse_args()
    # input_path = '../data/output/baseline_ext_en.csv'
    # output_path = '../data/output/001.csv'
    df = pd.read_csv(options.input)
    df['after'] = df['after'].astype(str).map(electronic_transformer)
    df.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)

if __name__ == '__main__':
    main()