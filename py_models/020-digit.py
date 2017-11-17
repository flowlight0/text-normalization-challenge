import csv

import pandas

from py_models.not_found_class_identifier import load_prediction
from py_models.utils import default_options, digit_mapping, apply_transformation
from py_utils.base import default_logger


def digit_transformer(s):
    return ' '.join(digit_mapping[c] for c in s if c.isdigit())


def main():
    options = default_options()
    data = load_prediction(options.test_file, options.counter)
    data = data[data['class'] == 'DIGIT']
    data['after'] = data.before.map(digit_transformer).values
    logger.info("Data.shape: {}".format(data.shape))
    print(data)
    df_pred = apply_transformation(data, options)
    df_pred_old = pandas.read_csv(options.input)
    print((df_pred.after != df_pred_old.after).sum())
    df_pred.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    logger = default_logger(__file__)
    main()
