import csv

import pandas

from py_models.not_found_class_identifier import load_prediction
from py_models.utils import default_options, apply_transformation
from py_utils.base import default_logger


def letter_filter(c):
    return c.isalnum() or c == '&' or c == 'é'


def letter_transformer(c):
    if c == '&':
        return 'and'
    elif c == 'é':
        return 'e acute'
    else:
        return c.lower()


def letters_transformer_(s):
    return ' '.join(letter_transformer(t) for t in list(str(s).strip()) if letter_filter(t))


def letters_transformer(s):
    if type(s) == float:
        return 'n a'
    elif s.endswith("'s"):
        return letters_transformer(s[:-2]) + "'s"
    elif len(s) > 2 and s[-1] == 's':
        return letters_transformer(s[:-1]) + "'s"
    else:
        return letters_transformer_(s)


def main():
    options = default_options()
    data = load_prediction(options.test_file, options.counter)
    data = data[data['class'] == 'LETTERS']
    data['after'] = data.before.map(letters_transformer).values
    logger.info("Data.shape: {}".format(data.shape))
    logger.info(data)

    df_pred = apply_transformation(data, options)
    df_pred_old = pandas.read_csv(options.input)
    print((df_pred.after != df_pred_old.after).sum())
    df_pred.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    logger = default_logger(__file__)
    main()
