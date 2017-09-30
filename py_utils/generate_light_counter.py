import os
from collections import defaultdict

import joblib
import pandas as pd
from typing import List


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
    INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input')
    OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/output')

    df_names = [os.path.join(os.path.join(INPUT_PATH, 'en_train.csv')),
                os.path.join(os.path.join(INPUT_PATH, 'en_test.csv'))]
    input_counter_name = os.path.join(OUTPUT_PATH, 'counter.pkl')
    output_counter_name = os.path.join(OUTPUT_PATH, 'counter_light.pkl')
    generate_light_counter(input_counter_name, df_names, output_counter_name)

if __name__ == '__main__':
    main()