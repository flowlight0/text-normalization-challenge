import csv

import pandas
from tqdm import tqdm

from py_models.not_found_class_identifier import load_prediction
from py_models.utils import default_options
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
    if s == 'IEEE':
        return 'i triple e'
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
    print(data)

    index2pred = dict()
    for sentence_id, token_id, before, after, c in zip(data.sentence_id, data.token_id, data.before, data.after, data['class']):
        key = "{}_{}".format(sentence_id, token_id)
        index2pred[key] = after
    print(index2pred)

    new_after = []
    df_pred = pandas.read_csv(options.input)
    for index, (i, after) in tqdm(enumerate(zip(df_pred.id, df_pred.after))):
        new_after.append(index2pred[i] if i in index2pred else after)
    df_pred['after'] = new_after
    df_pred_old = pandas.read_csv(options.input)
    print((df_pred.after != df_pred_old.after).sum())
    df_pred.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)

if __name__ == '__main__':
    logger = default_logger(__file__)
    main()
