import csv
import re

import pandas

from py_models.not_found_class_identifier import load_prediction
from py_models.utils import default_options, digit_mapping, apply_transformation
from py_utils.base import default_logger


def telephone_transformer(s):
    def map_char(t):
        if t.isdigit():
            return digit_mapping[t]
        elif t.isalpha():
            return t.lower()
        else:
            return 'sil'

    res = ''
    for i, t in enumerate(s):
        c = map_char(t)
        if i == 0:
            if c != 'sil':
                res += c
            continue
        if c == 'sil':
            if res.endswith(c):
                continue
            res += ' sil'
        elif t.isalpha():
            if s[i - 1].islower():
                res += c
            else:
                res += ' ' + c
        else:
            res += ' ' + c
    return res.strip()


def main():
    options = default_options()
    data = load_prediction(options.test_file, options.counter)
    data = data[data['class'] == 'TELEPHONE']
    data['after'] = data.before.map(telephone_transformer).values
    logger.info("Data.shape: {}".format(data.shape))
    print(data)
    df_pred = apply_transformation(data, options)
    df_pred_old = pandas.read_csv(options.input)
    print((df_pred.after != df_pred_old.after).sum())
    df_pred.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    logger = default_logger(__file__)
    main()
