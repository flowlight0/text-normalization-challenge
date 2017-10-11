import csv
import os

import joblib
import pandas as pd

from py_models.base import INPUT_PATH, OUTPUT_PATH
from py_models.letters_transformer import letters_transformer


def main():
    df_test = pd.read_csv(os.path.join(INPUT_PATH, 'en_test.csv'))
    df_004 = pd.read_csv(os.path.join(OUTPUT_PATH, '003.csv'))
    assert len(df_004) == len(df_test)
    mapping_counter = joblib.load(os.path.join(OUTPUT_PATH, 'counter_light.pkl'))
    df_004['before'] = df_test['before']
    df_004['changed'] = df_test.before.astype(str).map(lambda s: s in mapping_counter).astype(int)
    print(df_004[df_004['changed'] == 0])
    print(df_004.head())

    df_004['after'] = df_004.apply(letters_transformer, axis=1)
    df_004[['id', 'after']].to_csv(os.path.join(OUTPUT_PATH, '002.csv'), index=False, quoting=csv.QUOTE_NONNUMERIC)

if __name__ == '__main__':
    main()
