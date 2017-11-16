import argparse
import csv
import os

import joblib
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from py_utils.base import INPUT_PATH, default_logger, LoggingTimer

mem = joblib.Memory(cachedir='cache', verbose=1)


def get_prev_word(df, idx, offset):
    curr_sentence_id = df.sentence_id.loc[idx]
    prev_sentence_id = df.sentence_id.loc[idx - offset] if idx >= offset else -1
    return df.before.loc[idx - offset] if curr_sentence_id == prev_sentence_id else ''


def get_next_word(df, idx, offset):
    curr_sentence_id = df.sentence_id.loc[idx]
    prev_sentence_id = df.sentence_id.loc[idx + offset] if (idx + offset) in df.index else -1
    return df.before.loc[idx + offset] if curr_sentence_id == prev_sentence_id else ''


def get_matrix(df_original, df_hyphen):
    prev_words1 = []
    prev_words2 = []
    next_words1 = []
    next_words2 = []
    tmp = df_hyphen.copy(True)

    for idx in df_hyphen.index:
        prev_words1.append(get_prev_word(df_original, idx, 1))
        prev_words2.append(get_prev_word(df_original, idx, 2))
        next_words1.append(get_next_word(df_original, idx, 1))
        next_words2.append(get_next_word(df_original, idx, 2))

    feature_columns = []
    for (label, words) in zip(['p1', 'p2', 'n1', 'n2'], [prev_words1, prev_words2, next_words1, next_words2]):
        feature = label + '-isdigit'
        tmp[feature] = list(map(lambda s: str(s).isdigit(), words))
        feature_columns.append(feature)
    for (label, words) in zip(['p1', 'n1'], [prev_words1, next_words1]):
        feature = label + '-numdigit'
        tmp[feature] = list(map(lambda s: sum([c.isdigit() for c in str(s)]), words))
        feature_columns.append(feature)

    number_diff_feature = 'numdiff'
    number_diffs = []
    for pw1, nw1 in zip(prev_words1, next_words1):
        if pw1.isdigit() and nw1.isdigit():
            number_diffs.append(int(nw1) % 100 - int(pw1) % 100)
        else:
            number_diffs.append(-1000)
    feature_columns.append(number_diff_feature)
    tmp[number_diff_feature] = number_diffs
    return tmp, feature_columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--test_file', type=str)
    options = parser.parse_args()

    logger = default_logger(__file__)
    with LoggingTimer(logger, "Main"):
        with LoggingTimer(logger, "Read data frames"):
            df_train = pd.read_csv(os.path.join(INPUT_PATH, 'en_train.csv'))
            df_test = pd.read_csv(options.test_file)

        with LoggingTimer(logger, "Filter by 'before = :'"):
            df_train_colon = df_train[df_train.before == ':']
            df_test_colon = df_test[df_test.before == ':']

        with LoggingTimer(logger, "Create feature matrices"):
            X, feature_columns = get_matrix(df_train, df_train_colon)
            y = (df_train_colon.after == ':').astype(int).values.ravel()

        with LoggingTimer(logger, "Prepare XGB datasets"):
            X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.3, random_state=114514, stratify=y)
            X_test, _ = get_matrix(df_test, df_test_colon)
            D_train = xgb.DMatrix(X_train[feature_columns].astype(int), label=y_train)
            D_valid = xgb.DMatrix(X_valid[feature_columns].astype(int), label=y_valid)
            D_test = xgb.DMatrix(X_test[feature_columns].astype(int))

        with LoggingTimer(logger, "Train XGBoost model"):
            params = {
                "objective": "binary:logistic",
                "eval_metric": "error",
                "eta": 0.02,
                "max_depth": 5
            }
            bst = xgb.train(dtrain=D_train, num_boost_round=50, evals=[(D_train, 'train'), (D_valid, 'valid')],
                            params=params,
                            early_stopping_rounds=10)
            logger.info('valid baseline: %f', float(y_valid.mean()))
            y_pred = (bst.predict(D_valid) > 0.5).astype(int)
            logger.info('valid prediction: %f', float((y_valid == y_pred).mean()))

        df_pred = pd.read_csv(options.input)
        df_pred.loc[X_test.index, 'after'] = list(map(lambda b: ':' if b else 'to', bst.predict(D_test) > 0.5))
        df_pred.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    main()
