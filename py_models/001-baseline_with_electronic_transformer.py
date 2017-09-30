import csv

import pandas as pd

from py_models.electronic_transformer import electronic_transformer


def main():
    input_path = '../data/output/baseline_ext_en.csv'
    output_path = '../data/output/001.csv'
    df = pd.read_csv(input_path)
    df['after'] = df['after'].astype(str).map(electronic_transformer)
    df.to_csv(output_path, index=False, quoting=csv.QUOTE_NONNUMERIC)

if __name__ == '__main__':
    main()