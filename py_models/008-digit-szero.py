import csv
import gc
import os
from collections import defaultdict
from typing import List

import joblib
import pandas
import xgboost
from sklearn.cross_validation import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from py_models.utils import token_concat
from py_utils.base import default_logger, LoggingTimer, read_single_df_with_prediction, read_counter, DATA_INPUT_PATH, \
    WORKING_PATH, OUTPUT_PATH, INPUT_PATH

mem = joblib.Memory(cachedir='cache', verbose=1)

@mem.cache
def load_train_table():
    with LoggingTimer(logger, "Load dataframes"):
        df0 = read_single_df_with_prediction(os.path.join(DATA_INPUT_PATH, 'en-00000-of-00100'), 0,
                                             os.path.join(WORKING_PATH, 'en-00000-of-00100.000.csv'),
                                             os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
        df1 = read_single_df_with_prediction(os.path.join(DATA_INPUT_PATH, 'en-00001-of-00100'), 1,
                                             os.path.join(WORKING_PATH, 'en-00001-of-00100.000.csv'),
                                             os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))

        df1['sentence_id'] += df0.sentence_id.max() + 1
        df: pandas.DataFrame = pandas.concat([df0, df1])
        del df0, df1
        gc.collect()

    with LoggingTimer(logger, "Load counter"):
        counter = read_counter(os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
    return nonzero_digits_table(df, counter)

def nonzero_digits_table(df, counter):
    with LoggingTimer(logger, "Compute before set"):
        df_digit = df[df.before.astype(str).str.isdigit()]
        df_digit_c = df_digit[df_digit.before.astype(str).map(lambda s: s in counter)]
        df_digit_n = df_digit_c[df_digit_c.before.astype(str).map(lambda s: len(counter[s]) > 1)]
        df_digit_nd = df_digit_n[df_digit_n.before.astype(str).map(lambda s: 'DATE' not in counter[s])]

        def diverse_output(counter, s):
            output_set = set()
            for c in counter[s].keys():
                output_set.add(counter[s][c].most_common(1)[0][0])
            return len(output_set) > 1

        df_digit_ndo = df_digit_nd[df_digit_nd.before.astype(str).map(lambda s: diverse_output(counter, s))]
        df_digit_z = df_digit_ndo[df_digit_ndo.before.map(lambda s: s[0] == '0')]
        before_set = set(df_digit_z.before)

    with LoggingTimer(logger, "Compute context and merge it"):
        df_sentences = get_contexts(df, before_set)
        df_sentences.reset_index(inplace=True)
        return df[df.before.astype(str).isin(before_set)].merge(df_sentences, on=['sentence_id'], how='inner')

def get_contexts(df, before_set):
    tmp_df = df[df.before.astype(str).isin(before_set)][['sentence_id']]
    tmp_df.drop_duplicates(inplace=True)
    sen_df = df.merge(tmp_df, on=['sentence_id'], how='inner')
    return sen_df.groupby(by=['sentence_id']).apply(token_concat)

@mem.cache
def load_test_table():
    df_test = pandas.read_csv(os.path.join(INPUT_PATH, 'en_test.csv'), na_values='', dtype={
        "sentence_id": int,
        "token_id": int,
        "before": str,
    })

    with LoggingTimer(logger, "Load counter"):
        counter = read_counter(os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
    return nonzero_digits_table(df_test, counter)

@mem.cache
def load_smaller_counter(token_set):
    with LoggingTimer(logger, "Load counter"):
        counter = read_counter(os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))

    new_counter = defaultdict(dict)
    for k, v in counter.items():
        if k in token_set:
            new_counter[k] = v
    return new_counter


def create_features_(df):
    def get(sentence: List[str], index: int) -> str:
        if 0 <= index and index < len(sentence):
            return sentence[index].strip()
        else:
            return ''

    def get_number(sentence: List[str], index: int) -> int:
        word = get(sentence, index)
        try:
            return int(word) if word.isdigit() else -1
        except ValueError:
            return -1

    def isfloat(x):
        try:
            a = float(x)
        except ValueError:
            return False
        else:
            return True

    def is_percent(sentence: List[str], index: int) -> bool:
        word = get(sentence, index)
        return word != '' and word[-1] == '%' and isfloat(word[:-1])

    def is_month(sentence: List[str], index: int) -> bool:
        word = get(sentence, index)
        for mon in ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']:
            if mon.lower() in word.lower():
                return True
        return False

    res = df.copy(deep=True)
    columns = ['number', 'token_id', 'next_hyphen', 'prev_hyphen', 'next_digit2', 'prev_digit2', 'next_number',
               'prev_number', 'prev_capital1', 'prev_capital3', 'next_percent2', 'prev_colon', 'next_colon',
               'next_alpha', 'prev_alpha', 'next_slash', 'prev_slash', 'prev_capital1_all', 'prev_capital3_all',
               'prev_month', 'prev_diff', 'next_diff', 'next_alnum', 'prev_alnum', 'next_char', 'oo']
    features = {column: [] for column in columns}

    for i, row in tqdm(df.iterrows()):
        token_id = row['token_id']
        sentence = row['sentence_before']
        features['number'].append(int(row['before'].strip()))
        features['token_id'].append(token_id)
        features['next_hyphen'].append(get(sentence, token_id + 1) == '-')
        features['prev_hyphen'].append(get(sentence, token_id - 1) == '-')
        features['next_colon'].append(get(sentence, token_id + 1) == ':')
        features['prev_colon'].append(get(sentence, token_id - 1) == ':')
        features['next_digit2'].append(get(sentence, token_id + 2).isdigit())
        features['prev_digit2'].append(get(sentence, token_id - 2).isdigit())
        features['next_number'].append(get_number(sentence, token_id + 2))
        features['prev_number'].append(get_number(sentence, token_id - 2))
        features['prev_capital1'].append(any(t.isupper() for t in get(sentence, token_id - 1)))
        features['prev_capital3'].append(any(t.isupper() for t in get(sentence, token_id - 3)))
        features['prev_capital1_all'].append(all(t.isupper() for t in get(sentence, token_id - 1)))
        features['prev_capital3_all'].append(all(t.isupper() for t in get(sentence, token_id - 3)))
        features['next_percent2'].append(is_percent(sentence, token_id + 2))
        features['next_alpha'].append(get(sentence, token_id + 2).isalpha())
        features['prev_alpha'].append(get(sentence, token_id - 2).isalpha())
        features['next_alnum'].append(get(sentence, token_id + 2).isalnum())
        features['prev_alnum'].append(get(sentence, token_id - 2).isalnum())
        features['next_slash'].append(get(sentence, token_id + 1) == '/')
        features['prev_slash'].append(get(sentence, token_id - 1) == '/')
        features['prev_month'].append(is_month(sentence, token_id - 1))
        features['prev_diff'].append(
            get_number(sentence, token_id) % 100 - get_number(sentence, token_id - 2) % 100)
        features['next_diff'].append(
            get_number(sentence, token_id + 2) % 100 - get_number(sentence, token_id) % 100)
        features['next_char'].append(get_number(sentence, token_id + 1) in ['a', 'b', 'c', 'd', 'p'])
        features['oo'].append(get(sentence, token_id) == '00')

    for column in columns:
        res.loc[:, column] = features[column]
    return res, columns, 'class'


def build_model():
    with LoggingTimer(logger, "Load training dataset"):
        df_train = load_train_table()
        df_train['class'] = df_train['class'].map(lambda s: 'CARDINAL' if s == 'DECIMAL' else s)

    data, feature_columns, label_column = create_features_(df_train)
    with LoggingTimer(logger, "feature_preprocessing"):
        X, y = data[feature_columns], data[label_column]
        encoder = LabelEncoder()
        y = encoder.fit_transform(y)

    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.3, random_state=2, stratify=y)
    D_train = xgboost.DMatrix(X_train, label=y_train)
    D_valid = xgboost.DMatrix(X_valid, label=y_valid)
    params = {
        "objective": "multi:softmax",
        "eval_metric": "merror",
        "eta": 0.03,
        "max_depth": 8,
        'colsample_bylevel': 0.5,
        "num_class": 3
    }
    bst = xgboost.train(dtrain=D_train, num_boost_round=500, evals=[(D_train, 'train'), (D_valid, 'valid')],
                        params=params, early_stopping_rounds=10)

    print(data.iloc[X_valid[y_valid != bst.predict(D_valid)].index])
    return bst, encoder


def main():
    with LoggingTimer(logger, "Load training dataset"):
        df_train = load_train_table()
    with LoggingTimer(logger, "Load test dataset"):
        df_test = load_test_table()
    counter = load_smaller_counter(set(df_train.before).union(set(df_test.before)))
    logger.info("Baseline accuracy: {}".format((df_train.prediction == df_train.after).mean()))

    bst, encoder = build_model()

    with LoggingTimer(logger, "Predict class"):
        data, feature_columns, label_column = create_features_(df_test)
        X_test = data[feature_columns]
        D_test = xgboost.DMatrix(X_test)
        p_test = bst.predict(D_test)
        p_class = encoder.inverse_transform(p_test.astype(int))
        data['class'] = list(p_class)

    with LoggingTimer(logger, "Create new prediction"):
        df_pred = pandas.read_csv(os.path.join(OUTPUT_PATH, '007.csv'), quoting=csv.QUOTE_NONNUMERIC)
        new_after = []
        index2pred = dict()
        for sentence_id, token_id, before, c in zip(data.sentence_id, data.token_id, data.before, data['class']):
            key = "{}_{}".format(sentence_id, token_id)
            value = counter[str(before)][c].most_common(1)[0][0]
            index2pred[key] = value

        for index, (i, after) in tqdm(enumerate(zip(df_pred.id, df_pred.after))):
            new_after.append(index2pred[i] if i in index2pred else after)
        df_pred['after'] = new_after
        df_pred.to_csv(os.path.join(OUTPUT_PATH, '008.csv'), index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    logger = default_logger(__file__)
    with LoggingTimer(logger, "Main"):
        main()