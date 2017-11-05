import csv
import gc
import os
import warnings
from collections import defaultdict
from logging import Logger
from typing import List, Tuple

import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

warnings.filterwarnings('ignore')

import pandas
import xgboost

from py_utils.base import read_single_df_with_prediction, read_counter, default_logger, LoggingTimer, DATA_INPUT_PATH, \
    WORKING_PATH, OUTPUT_PATH, INPUT_PATH

mem = joblib.Memory(cachedir='cache', verbose=1)


def token_concat(group):
    group = group.sort_values(by='token_id')
    return pandas.Series({
        'sentence_before': list(group['before'].astype(str)),
        'sentence_after': list(group['after'].astype(str)),
        'sentence_class': list(group['class'].astype(str))
    })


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


def get_contexts(df, before_set, cls=None):
    if cls is not None:
        tmp_df = df[(df.before.astype(str).isin(before_set)) & (df['class'] == cls)][['sentence_id', 'df_id']]
    else:
        tmp_df = df[df.before.astype(str).isin(before_set)][['sentence_id', 'df_id']]
    tmp_df.drop_duplicates(inplace=True)
    sen_df = df.merge(tmp_df, on=['sentence_id', 'df_id'], how='inner')
    return sen_df.groupby(by=['df_id', 'sentence_id']).apply(token_concat)


def load_datelike_cardinals_train(df: pandas.DataFrame, counter: defaultdict) -> pandas.DataFrame:
    def counter_total(d):
        return sum([sum(d[cls].values()) for cls in d.keys()])

    df_wa = df[df.after != df.prediction]
    df_wa_cardinal = df_wa[(df_wa['class'] == 'CARDINAL') & (df_wa['counter'])]
    df_wa_cardinal_filtered = df_wa_cardinal[
        df_wa_cardinal.before.map(lambda s: counter_total(counter[s.strip()]) >= 5)]
    df_wa_cardinal_like_date = df_wa_cardinal_filtered[
        df_wa_cardinal_filtered.before.map(lambda s: 'DATE' in counter[s.strip()])]
    vc = df_wa_cardinal_like_date.before.str.strip()
    vc = vc[vc.str.isdigit()].value_counts()
    before_set = set(vc.index.values.astype(str))
    df_datelike = get_contexts(df, before_set)
    df_datelike.reset_index(inplace=True)
    df_datelike_data = df[df.before.astype(str).isin(before_set)].merge(df_datelike, on=['df_id', 'sentence_id'],
                                                                        how='inner')
    return df_datelike_data


def create_features_(df):
    res = df.copy(deep=True)
    columns = ['number', 'token_id', 'next_hyphen', 'prev_hyphen', 'next_digit2', 'prev_digit2', 'next_number',
               'prev_number', 'prev_capital1', 'prev_capital3', 'next_percent2', 'prev_colon', 'next_colon',
               'next_alpha', 'prev_alpha', 'next_slash', 'prev_slash', 'prev_capital1_all', 'prev_capital3_all',
               'prev_month', 'prev_diff', 'next_diff', 'next_alnum', 'prev_alnum', 'next_char']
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
        #        features['next_comma'].append(get(sentence, token_id + 2) == ',')
        #        features['next_paren'].append(get(sentence, token_id + 2) == ')')
        features['next_slash'].append(get(sentence, token_id + 1) == '/')
        features['prev_slash'].append(get(sentence, token_id - 1) == '/')
        features['prev_month'].append(is_month(sentence, token_id - 1))
        features['prev_diff'].append(
            get_number(sentence, token_id) % 100 - get_number(sentence, token_id - 2) % 100)
        features['next_diff'].append(
            get_number(sentence, token_id + 2) % 100 - get_number(sentence, token_id) % 100)
        features['next_char'].append(get_number(sentence, token_id + 1) in ['a', 'b', 'c', 'd', 'p'])

    for column in columns:
        res.loc[:, column] = features[column]
    return res, columns, 'class'


@mem.cache
def load_datelike_cardinals(logger: Logger) -> pandas.DataFrame:
    cache_path = os.path.join(WORKING_PATH, '007_load_datelike_cardinals_cache.pkl')
    if os.path.exists(cache_path):
        logger.info("Find a cached file: %s", cache_path)
        return joblib.load(cache_path)

    df0 = read_single_df_with_prediction(os.path.join(DATA_INPUT_PATH, 'en-00000-of-00100'), 0,
                                         os.path.join(WORKING_PATH, 'en-00000-of-00100.000.csv'),
                                         os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
    df1 = read_single_df_with_prediction(os.path.join(DATA_INPUT_PATH, 'en-00001-of-00100'), 1,
                                         os.path.join(WORKING_PATH, 'en-00001-of-00100.000.csv'),
                                         os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
    df: pandas.DataFrame = pandas.concat([df0, df1])
    df.reset_index(drop=True, inplace=True)
    del df0, df1
    gc.collect()
    counter = read_counter(os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
    df_datelike_cardinals = load_datelike_cardinals_train(df, counter=counter)
    joblib.dump(df_datelike_cardinals, cache_path)
    return df_datelike_cardinals


@mem.cache
def create_train_features(logger: Logger):
    cache_path = os.path.join(WORKING_PATH, '007_create_train_features_cache.pkl')
    if os.path.exists(cache_path):
        logger.info("Find a cached file: %s", cache_path)
        return joblib.load(cache_path)

    with LoggingTimer(logger, "load_datelike_cardinals"):
        df_datelike_cardinals = load_datelike_cardinals(logger)

    with LoggingTimer(logger, "create_featrues_"):
        data, feature_columns, label_column = create_features_(df_datelike_cardinals)

    with LoggingTimer(logger, "feature_preprocessing"):
        X, y = data[feature_columns], data[label_column]
        encoder = LabelEncoder()
        y = encoder.fit_transform(y)

    joblib.dump((X, y, encoder), cache_path)
    return X, y, encoder


@mem.cache
def build_model(logger: Logger) -> Tuple[xgboost.Booster, LabelEncoder]:
    X, y, encoder = create_train_features(logger)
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
    return bst, encoder


@mem.cache
def build_test_data():
    def counter_total(d):
        return sum([sum(d[cls].values()) for cls in d.keys()])

    def counter_class_total(d, cls):
        return sum(d[cls].values())

    def inner_token_concat(group):
        group = group.sort_values(by='token_id')
        return pandas.Series({
            'sentence_before': list(group['before'].astype(str))
        })

    def inner_get_contexts(df, before_set, cls=None):
        if cls is not None:
            tmp_df = df[(df.before.astype(str).isin(before_set)) & (df['class'] == cls)][['sentence_id']]
        else:
            tmp_df = df[df.before.astype(str).isin(before_set)][['sentence_id']]
        tmp_df.drop_duplicates(inplace=True)
        sen_df = df.merge(tmp_df, on=['sentence_id'], how='inner')
        return sen_df.groupby(by=['sentence_id']).apply(inner_token_concat)

    df_test = pandas.read_csv(os.path.join(INPUT_PATH, 'en_test.csv'), na_values='', dtype={
        "sentence_id": int,
        "token_id": int,
        "before": str,
    })
    counter = read_counter(os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))

    df_test['counter'] = df_test.before.map(lambda s: s in counter).values
    df_filtered = df_test[df_test['counter']]
    df_filtered = df_filtered[df_filtered.before.map(lambda s: 'DATE' in counter[s] and 'CARDINAL' in counter[s])]
    df_filtered = df_filtered[df_filtered.before.map(lambda s: counter_total(counter[s]) >= 5)]
    df_filtered = df_filtered[df_filtered.before.map(
        lambda s: counter_class_total(counter[s], 'DATE') >= counter_class_total(counter[s], 'CARDINAL'))]
    df_filtered = df_filtered[df_filtered.before.map(
        lambda s: counter[s]['CARDINAL'].most_common(1)[0][0] != counter[s]['DATE'].most_common(1)[0][0])]

    word_set = set(df_filtered.before)
    df_context = inner_get_contexts(df_test, word_set)
    df_context.reset_index(inplace=True)
    df = df_test[df_test.before.astype(str).isin(word_set)].merge(df_context, on=['sentence_id'],
                                                                        how='inner')
    data, feature_columns, label_column = create_features_(df)
    return data, feature_columns, label_column


def main(logger: Logger):
    with LoggingTimer(logger, "Main"):
        bst, encoder = build_model(logger)

        with LoggingTimer(logger, "create_featrues_"):
            data, feature_columns, _ = build_test_data()

        with LoggingTimer(logger, "feature_preprocessing"):
            X_test = data[feature_columns]
            D_test = xgboost.DMatrix(X_test)
            p_test = bst.predict(D_test)
            p_class = encoder.inverse_transform(p_test.astype(int))
            data['class'] = list(p_class)

        with LoggingTimer(logger, "Create new prediction"):
            df_pred = pandas.read_csv(os.path.join(OUTPUT_PATH, '006.csv'), quoting=csv.QUOTE_NONNUMERIC)
            new_after = []
            index2pred = dict()
            counter = read_counter(os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
            for sentence_id, token_id, before, c in zip(data.sentence_id, data.token_id, data.before, data['class']):
                key = "{}_{}".format(sentence_id, token_id)
                value = counter[str(before)][c].most_common(1)[0][0]
                index2pred[key] = value

            for index, (i, after) in tqdm(enumerate(zip(df_pred.id, df_pred.after))):
                new_after.append(index2pred[i] if i in index2pred else after)
            df_pred['after'] = new_after
            df_pred.to_csv(os.path.join(OUTPUT_PATH, '007.csv'), index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    main(default_logger(__file__))
