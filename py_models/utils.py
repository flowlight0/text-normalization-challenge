import argparse

import os

import gc
import pandas

from py_utils.base import read_single_df_with_prediction_, DATA_INPUT_PATH, WORKING_PATH, OUTPUT_PATH


def token_concat(group):
    group = group.sort_values(by='token_id')
    return pandas.Series({
        'sentence_before': list(group['before'].astype(str)),
    })


def default_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--test_file', type=str)
    parser.add_argument('--counter', type=str)
    options = parser.parse_args()
    return options


def default_dataframe(counter):
    df0 = read_single_df_with_prediction_(os.path.join(DATA_INPUT_PATH, 'en-00000-of-00100'), 0,
                                          os.path.join(WORKING_PATH, 'en-00000-of-00100.000.csv'),
                                          counter)
    df1 = read_single_df_with_prediction_(os.path.join(DATA_INPUT_PATH, 'en-00001-of-00100'), 1,
                                          os.path.join(WORKING_PATH, 'en-00001-of-00100.000.csv'),
                                          counter)
    df1['sentence_id'] += df0.sentence_id.max() + 1
    df: pandas.DataFrame = pandas.concat([df0, df1])
    del df0, df1
    gc.collect()
    return df


def counter_total(d):
    return sum([sum(d[cls].values()) for cls in d.keys()])

def counter_class_total(d, cls):
    return sum(d[cls].values())