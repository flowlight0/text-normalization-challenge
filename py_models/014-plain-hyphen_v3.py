import argparse
import csv
import re

import pandas as pd

from py_models.electronic_transformer import electronic_transformer

pattern = re.compile(r'^[a-z]+-[a-z]+$')


def transformer(string: str) -> str:
    if pattern.match(string):
        return string.replace('-', '!!!!!!!!')
    else:
        return string


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str, default=None)
    options = parser.parse_args()

    df = pd.read_csv(options.input)
    df['after'] = df['after'].astype(str).map(transformer)
    df.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)

if __name__ == '__main__':
    main()
