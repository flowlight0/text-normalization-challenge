import csv
import re

import pandas

from py_models.not_found_class_identifier import load_prediction
from py_models.utils import default_options, digit_mapping, apply_transformation
from py_utils.base import default_logger


def electronic_transformer__(i, c):
    if c == '.':
        return 'dot'
    if c == ':':
        return 'colon'
    if c == '/':
        return 'slash'
    if c == '-':
        return 'dash'
    if c == '_':
        return 'u n d e r s c o r e'
    if c == '#':
        return 'hash' if i > 0 else 'hash tag'
    if c == ',':
        return 'c o m m a'
    if c == '%':
        return 'p e r c e n t'
    if c.isdigit():
        return ' '.join(list(digit_mapping[c]))
    return c.lower()


def electronic_transformer_(s):
    if len(s) == 0:
        return ''
    elif s[0] == '#':
        return 'hash tag ' + s[1:].lower()
    res = ' '.join(electronic_transformer__(i, t) for i, t in enumerate(list(str(s).strip())))
    return res.replace(' c o m slash', ' com slash')


def number_transformer_(s):
    #    I want great transformation rule for numbers
    #     return num2words(float(s))
    return electronic_transformer_(s)


def electronic_transformer(s):
    if s == '':
        return s

    token_nonnumeric = re.split(r'[0-9]+', s)
    token_numeric = re.findall(r'[0-9]+', s)
    assert (len(token_nonnumeric) == len(token_numeric) + 1)
    token_nonnumeric = [electronic_transformer_(token) for token in token_nonnumeric]
    token_numeric = [number_transformer_(token) for token in token_numeric]
    assert (len(token_nonnumeric) == len(token_numeric) + 1)

    res = token_nonnumeric[0]
    for i in range(len(token_numeric)):
        res += ' ' + token_numeric[i]
        res += ' ' + token_nonnumeric[i + 1]
    while res != res.replace('  ', ' '):
        res = res.replace('  ', ' ')
    return res.strip()


def main():
    options = default_options()
    data = load_prediction(options.test_file, options.counter)
    data = data[data['class'] == 'ELECTRONIC']
    data['after'] = data.before.map(electronic_transformer).values
    logger.info("Data.shape: {}".format(data.shape))
    logger.info(data)

    df_pred = apply_transformation(data, options)
    df_pred_old = pandas.read_csv(options.input)
    print((df_pred.after != df_pred_old.after).sum())
    df_pred.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    logger = default_logger(__file__)
    main()
