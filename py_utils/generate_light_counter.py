import argparse
import os
from collections import defaultdict
from typing import List

import joblib
import pandas as pd


def generate_light_counter(i_name: str, related_df_names: List[str], o_name: str):
    related_words = set()
    for df_name in related_df_names:
        print("Read", df_name)
        df = pd.read_csv(df_name)
        for word in df.before:
            related_words.add(word)
    print('Related Word Count: ', len(related_words))

    counter: defaultdict = joblib.load(i_name)
    print('#words in the input counter: ', len(counter))
    counter_light = defaultdict()
    for k, v in counter.items():
        if k in related_words:
            counter_light[k] = v
    print('#words in the output counter: ', len(counter_light))
    joblib.dump(counter_light, o_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--map', type=str)
    parser.add_argument('--output', type=str)
    parser.add_argument('--tables', type=str, default=[], action='append')
    options = parser.parse_args()
    generate_light_counter(options.map, options.tables, options.output)

if __name__ == '__main__':
    main()