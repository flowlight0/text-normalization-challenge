import argparse
import gc
import os

import pandas
from tqdm import tqdm

from py_utils.base import read_single_df_with_prediction_, DATA_INPUT_PATH, WORKING_PATH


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


def apply_transformation(data, options):
    index2pred = dict()
    for sentence_id, token_id, after in zip(data.sentence_id, data.token_id, data.after):
        key = "{}_{}".format(sentence_id, token_id)
        index2pred[key] = after
    new_after = []
    df_pred = pandas.read_csv(options.input)
    for index, (i, after) in tqdm(enumerate(zip(df_pred.id, df_pred.after))):
        new_after.append(index2pred[i] if i in index2pred else after)
    df_pred['after'] = new_after
    return df_pred

digit_mapping = {
    '0': 'o',
    '1': 'one',
    '2': 'two',
    '3': 'three',
    '4': 'four',
    '5': 'five',
    '6': 'six',
    '7': 'seven',
    '8': 'eight',
    '9': 'nine',
}