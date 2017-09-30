import csv
import os

import joblib
import pandas as pd

from py_models.base import INPUT_PATH, OUTPUT_PATH
from py_models.letters_transformer import letters_transformer


def main():
    df_test = pd.read_csv(os.path.join(INPUT_PATH, 'en_test.csv'))
    df_001 = pd.read_csv(os.path.join(OUTPUT_PATH, '001.csv'))
    assert len(df_001) == len(df_test)
    mapping_counter = joblib.load(os.path.join(OUTPUT_PATH, 'counter_light.pkl'))
    df_001['before'] = df_test['before']
    df_001['changed'] = df_test.before.astype(str).map(lambda s: s in mapping_counter).astype(int)
    print(df_001[df_001['changed'] == 0])
    print(df_001.head())
    df_001['after'] = df_001.apply(letters_transformer, axis=1)
    df_001[['id', 'after']].to_csv(os.path.join(OUTPUT_PATH, '002.csv'), index=False, quoting=csv.QUOTE_NONNUMERIC)

if __name__ == '__main__':
    main()
