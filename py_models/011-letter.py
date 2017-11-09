import csv
import gc
import os
from collections import defaultdict
from typing import List

import joblib
import pandas
import spacy
import xgboost
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from spacy.tokens.doc import Doc
from tqdm import tqdm

from py_models.utils import token_concat, counter_total, counter_class_total
from py_utils.base import default_logger, LoggingTimer, read_single_df_with_prediction, read_counter, DATA_INPUT_PATH, \
    WORKING_PATH, OUTPUT_PATH, INPUT_PATH

mem = joblib.Memory(cachedir='cache', verbose=1)


def int_to_roman(num: int) -> str:
    ints = (1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1)
    nums = ('M', 'CM', 'D', 'CD', 'C', 'XC', 'L', 'XL', 'X', 'IX', 'V', 'IV', 'I')
    result = ""
    for i in range(len(ints)):
        count = int(num / ints[i])
        result += nums[i] * count
        num -= ints[i] * count
    return result


roman_set = set()
for number in range(1, 4000):
    roman_set.add(int_to_roman(number))
    roman_set.add(int_to_roman(number) + "'s")


def diverse_output(counter, s):
    output_set = set()
    for c in counter[s].keys():
        output_set.add(counter[s][c].most_common(1)[0][0])
    return len(output_set) > 1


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
    return letter_table(df, counter)


def letter_table(df, counter):
    with LoggingTimer(logger, "Compute before set"):
        df_letter0 = df[df.before.map(lambda s: (s in counter) and ('LETTERS' in counter[s]))]
        df_letter1 = df_letter0[df_letter0.before.map(lambda s: diverse_output(counter, s))]
        df_letter2 = df_letter1[df_letter1.before.map(
            lambda s: counter_total(counter[s]) < counter_class_total(counter[s], 'LETTERS') * 1000)]
        df_letter3 = df_letter2[df_letter2.before != "'"]
        df_letter4 = df_letter3[~df_letter3.before.astype(str).isin(roman_set)]
        before_set = set(df_letter4.before)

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
    return letter_table(df_test, counter)


@mem.cache
def load_smaller_counter():
    with LoggingTimer(logger, "Load counter"):
        counter = read_counter(os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))

    before_set = set()
    with LoggingTimer(logger, "Load datasets"):
        df0 = read_single_df_with_prediction(os.path.join(DATA_INPUT_PATH, 'en-00000-of-00100'), 0,
                                             os.path.join(WORKING_PATH, 'en-00000-of-00100.000.csv'),
                                             os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
        df1 = read_single_df_with_prediction(os.path.join(DATA_INPUT_PATH, 'en-00001-of-00100'), 1,
                                             os.path.join(WORKING_PATH, 'en-00001-of-00100.000.csv'),
                                             os.path.join(OUTPUT_PATH, 'counter-6-100.light.pkl'))
        df_test = pandas.read_csv(os.path.join(INPUT_PATH, 'en_test.csv'), na_values='', dtype={
            "sentence_id": int,
            "token_id": int,
            "before": str,
        })
        before_set = before_set.union(set(df0.before))
        before_set = before_set.union(set(df1.before))
        before_set = before_set.union(set(df_test.before))

    new_counter = defaultdict(dict)
    for k, v in counter.items():
        if k in before_set or k.lower() in before_set:
            new_counter[k] = v
    return new_counter


def create_features_(df, counter, letter_code):
    def get(sentence: List[str], index: int) -> str:
        if 0 <= index < len(sentence):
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

    def number_with_hyphen(s: str) -> bool:
        if len(s) == 0:
            return False
        else:
            return s[-1] == '-' and s[:-1].isdigit()

    class TabTokenizer(object):
        def __init__(self, nlp):
            self.vocab = nlp.vocab

        def __call__(self, text):
            words = text.split('\t')
            # All tokens 'own' a subsequent space character in this tokenizer
            spaces = [True] * len(words)
            return Doc(self.vocab, words=words, spaces=spaces)

    res = df.copy(deep=True)
    features = defaultdict(list)
    nlp = spacy.load('en')
    nlp.make_doc = TabTokenizer(nlp)

    for i, (token_id, before, sentence) in tqdm(enumerate(zip(df.token_id, df.before, df.sentence_before))):
        doc = nlp('\t'.join(sentence))

        dic = counter[before]
        features['token_id'].append(token_id)
        features['length'].append(len(before.strip()))
        features['upper_length'].append(len([t for t in before.strip() if t.isupper()]))
        features['next_number'].append(get(sentence, token_id + 1).isdigit())
        features['prev_number'].append(get(sentence, token_id - 1).isdigit())
        features['next_length'].append(len(get(sentence, token_id + 1)))
        features['prev_length'].append(len(get(sentence, token_id - 1)))
        features['next_upper_length'].append(len([t for t in get(sentence, token_id + 1).strip() if t.isupper()]))
        features['prev_upper_length'].append(len([t for t in get(sentence, token_id - 1).strip() if t.isupper()]))

        features['prev_number_with_hyphen'].append(number_with_hyphen(get(sentence, token_id - 1)))
        features['has_plain'].append('PLAIN' in counter[before])
        features['has_ordinal'].append('ORDINAL' in counter[before])
        features['has_letters'].append('LETTERS' in counter[before])
        features['has_cardinal'].append('CARDINAL' in counter[before])
        features['has_verbatim'].append('VERBATIM' in counter[before])
        features['prev_upper'].append(is_upper_begin(get(sentence, token_id - 1)))
        features['next_upper'].append(is_upper_begin(get(sentence, token_id + 1)))
        #        features['prev_upper_length'].append(len([t for t in get(sentence, token_id - 1) if t.isupper()]))
        #        features['next_upper_length'].append(len([t for t in get(sentence, token_id + 1) if t.isupper()]))
        features['prev_nonalnum_char'].append(
            (len(get(sentence, token_id - 1)) == 1) and not (get(sentence, token_id - 1).isalnum()))
        features['next_nonalnum_char'].append(
            (len(get(sentence, token_id + 1)) == 1) and not (get(sentence, token_id + 1).isalnum()))
        features['letter_code'].append(letter_code[get(sentence, token_id)])

        features['prev_entity'].append(doc[token_id - 1].ent_type if token_id > 0 else -100)
        features['next_entity'].append(doc[token_id + 1].ent_type if token_id + 1 < len(doc) else -100)
        features['prev_pos'].append(doc[token_id - 1].pos if token_id > 0 else -100)
        features['next_pos'].append(doc[token_id + 1].pos if token_id + 1 < len(doc) else -100)
        features['prev_pos_pr'].append(doc[token_id - 1].pos_.startswith('PR') if token_id > 0 else False)
        features['next_pos_pr'].append(doc[token_id + 1].pos_.startswith('PR') if token_id + 1 < len(doc) else False)
        features['prev_tag'].append(doc[token_id - 1].tag if token_id > 0 else -100)
        features['next_tag'].append(doc[token_id + 1].tag if token_id + 1 < len(doc) else -100)
        features['prev_iob'].append(doc[token_id - 1].ent_iob if token_id > 0 else -100)
        features['next_iob'].append(doc[token_id + 1].ent_iob if token_id + 1 < len(doc) else -100)
        features['prev_dep'].append(doc[token_id - 1].dep if token_id > 0 else -100)
        features['next_dep'].append(doc[token_id + 1].dep if token_id + 1 < len(doc) else -100)

        features['prev_entity2'].append(doc[token_id - 2].ent_type if token_id > 1 else -100)
        features['next_entity2'].append(doc[token_id + 2].ent_type if token_id + 2 < len(doc) else -100)
        features['prev_pos2'].append(doc[token_id - 2].pos if token_id > 1 else -100)
        features['next_pos2'].append(doc[token_id + 2].pos if token_id + 2 < len(doc) else -100)
        features['prev_tag2'].append(doc[token_id - 2].tag if token_id > 1 else -100)
        features['next_tag2'].append(doc[token_id + 2].tag if token_id + 2 < len(doc) else -100)

        label_cands = ['LETTERS', 'VERBATIM', 'ORDINAL', 'PLAIN', 'CARDINAL']
        for label in label_cands:
            ratio = (counter_class_total(counter[before], label) + 3) / (
                counter_total(counter[before]) + 15) if label in counter[before] else 0
            features['{}_ratio'.format(label)].append(ratio)

    columns = list(features.keys())
    for column in columns:
        res.loc[:, column] = features[column]
    return res, columns, 'class'


def build_model(counter, letter_code):
    with LoggingTimer(logger, "Load training dataset"):
        df_train = load_train_table()

    data, feature_columns, label_column = create_features_(df_train, counter, letter_code)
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
        "max_depth": 12,
        'colsample_bylevel': 0.3,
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
    counter = load_smaller_counter()

    print(df_train.shape, df_test.shape)
    vc = df_train.before.append(df_test.before).value_counts()

    def get_letter_code():
        a = defaultdict(int)
        for i, key in enumerate(vc[vc >= 30].index):
            a[key] = i + 1
        return a

    letter_code = get_letter_code()
    print(letter_code)

    logger.info("Baseline accuracy: {}".format((df_train.prediction == df_train.after).mean()))
    bst, encoder = build_model(counter, letter_code)

    with LoggingTimer(logger, "Predict class"):
        data, feature_columns, label_column = create_features_(df_test, counter, letter_code)
        X_test = data[feature_columns]
        D_test = xgboost.DMatrix(X_test)
        p_test = bst.predict(D_test)
        p_class = encoder.inverse_transform(p_test.astype(int))
        data['class'] = list(p_class)

    with LoggingTimer(logger, "Create new prediction"):
        df_pred = pandas.read_csv(os.path.join(OUTPUT_PATH, '010.csv'), quoting=csv.QUOTE_NONNUMERIC)
        new_after = []
        index2pred = dict()
        for sentence_id, token_id, before, c in zip(data.sentence_id, data.token_id, data.before, data['class']):
            key = "{}_{}".format(sentence_id, token_id)
            if c in counter[str(before)]:
                value = counter[str(before)][c].most_common(1)[0][0]
            else:
                most_frequent = 0
                value = before
                for cl in counter[str(before)]:
                    p = counter[str(before)][cl].most_common(1)[0]
                    if most_frequent < p[1]:
                        most_frequent = p[1]
                        value = p[0]
            index2pred[key] = value

        for index, (i, after) in tqdm(enumerate(zip(df_pred.id, df_pred.after))):
            new_after.append(index2pred[i] if i in index2pred else after)
        df_pred['after'] = new_after
        df_pred.to_csv(os.path.join(OUTPUT_PATH, '011.csv'), index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    logger = default_logger(__file__)
    with LoggingTimer(logger, "Main"):
        main()
