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
        df_digit_z = df_digit_ndo[df_digit_ndo.before.map(lambda s: s[0] != '0')]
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

    def is_upper_begin(s: str) -> bool:
        return s[0].isupper() if len(s) > 0 else False

    def is_percent(sentence: List[str], index: int) -> bool:
        word = get(sentence, index)
        return word != '' and word[-1] == '%' and isfloat(word[:-1])

    res = df.copy(deep=True)
    features = defaultdict(list)
    for i, (token_id, before, sentence) in tqdm(enumerate(zip(df.token_id, df.before, df.sentence_before))):
        features['number'].append(int(before.strip()))
        features['number_length'].append(len(before.strip()))
        features['number_mod10'].append(int(before.strip()) % 10)
        features['token_id'].append(token_id)
        features['next_to'].append(get(sentence, token_id + 1) == 'to')
        features['prev_to'].append(get(sentence, token_id - 1) == 'to')
        features['next_hyphen'].append(get(sentence, token_id + 1) == '-')
        features['prev_hyphen'].append(get(sentence, token_id - 1) == '-')
        # features['next_comma_period'].append(get(sentence, token_id + 1) in ['.', ','])
        # features['prev_comma'].append(get(sentence, token_id - 1) == ',')
        features['prev_period'].append(get(sentence, token_id - 1) == '.')
        features['prev_boeing'].append(get(sentence, token_id - 1).lower().strip() == 'boeing')
        features['prev_p'].append(get(sentence, token_id - 1) == 'p')
        features['next_p'].append(get(sentence, token_id + 1) == 'p')
        features['prev_p2'].append(get(sentence, token_id - 2) == 'p')
        features['next_length'].append(len(get(sentence, token_id + 1)))
        features['prev_length'].append(len(get(sentence, token_id - 1)))
        features['prev_end_hyphen'].append(get(sentence, token_id - 1).endswith('-'))
        features['prev_end_hyphen2'].append(get(sentence, token_id - 2).endswith('-'))
        # features['prev_begin_hyphen'].append(get(sentence, token_id + 1).startswith('-'))
        # features['prev_begin_hyphen2'].append(get(sentence, token_id + 2).startswith('-'))
        features['next_capital1_all'].append(all(t.isupper() for t in get(sentence, token_id + 1)))
        features['prev_capital1_all'].append(all(t.isupper() for t in get(sentence, token_id - 1)))
        features['next_capital1_begin'].append(is_upper_begin(get(sentence, token_id + 1)))
        features['prev_capital1_begin'].append(is_upper_begin(get(sentence, token_id - 1)))
        features['prev_equal13'].append(get(sentence, token_id - 1) == get(sentence, token_id - 3))

        features['next_number2'].append(get(sentence, token_id + 2).isdigit())
        features['prev_number2'].append(get(sentence, token_id - 2).isdigit())

    columns = list(features.keys())
    for column in columns:
        res.loc[:, column] = features[column]
    return res, columns, 'class'


def build_model():
    with LoggingTimer(logger, "Load training dataset"):
        df_train = load_train_table()
        df_train.loc[df_train['class'] == 'DECIMAL', 'class'] = 'CARDINAL'
        #df_train.loc[df_train['class'] == 'VERBATIM', 'class'] = 'DIGIT'

    data, feature_columns, label_column = create_features_(df_train)
    with LoggingTimer(logger, "feature_preprocessing"):
        X, y = data[feature_columns], data[label_column]
        encoder = LabelEncoder()
        print(set(y))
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
        "num_class": len(set(y))
    }
    logger.info("Parameter: %s", params)
    bst = xgboost.train(dtrain=D_train, num_boost_round=500, evals=[(D_train, 'train'), (D_valid, 'valid')],
                        params=params, early_stopping_rounds=10)

    print(data.iloc[X_valid[y_valid != bst.predict(D_valid)].index])
    logger.info("Accuracy: %f", float((y_valid == bst.predict(D_valid)).mean()))
    data.iloc[X_valid[y_valid != bst.predict(D_valid)].index].to_csv('tmp.csv')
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
        df_pred = pandas.read_csv(os.path.join(OUTPUT_PATH, '008.csv'), quoting=csv.QUOTE_NONNUMERIC)
        new_after = []
        index2pred = dict()
        for sentence_id, token_id, before, c in zip(data.sentence_id, data.token_id, data.before, data['class']):
            key = "{}_{}".format(sentence_id, token_id)
            if c == 'VERBATIM':
                c = 'DIGIT'
            value = counter[str(before)][c].most_common(1)[0][0]
            index2pred[key] = value

        for index, (i, after) in tqdm(enumerate(zip(df_pred.id, df_pred.after))):
            new_after.append(index2pred[i] if i in index2pred else after)
        df_pred['after'] = new_after
        df_pred.to_csv(os.path.join(OUTPUT_PATH, '009.csv'), index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    logger = default_logger(__file__)
    with LoggingTimer(logger, "Main"):
        main()