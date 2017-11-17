import re
from collections import defaultdict
from typing import List

import joblib
import os
import spacy
import xgboost
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from spacy.tokens.doc import Doc
from tqdm import tqdm

from py_models.utils import token_concat, default_dataframe
from py_utils.base import default_logger, read_counter, LoggingTimer, OUTPUT_PATH, WORKING_PATH, read_test

mem = joblib.Memory(cachedir='cache', verbose=1)
logger = default_logger(__file__)


def get_contexts(df, before_set):
    tmp_df = df[df.before.astype(str).isin(before_set)][['sentence_id']]
    tmp_df.drop_duplicates(inplace=True)
    sen_df = df.merge(tmp_df, on=['sentence_id'], how='inner')
    return sen_df.groupby(by=['sentence_id']).apply(token_concat)


def create_features(full_df, row_selector):
    with LoggingTimer(logger, "Apply row selector"):
        df = row_selector(full_df)
    df_sentences = set(df.sentence_id)
    full_df = full_df[full_df.sentence_id.isin(df_sentences)]
    before_set = set(df.before.astype(str))
    with LoggingTimer(logger, "Get contexts"):
        context_df = get_contexts(full_df, before_set)
        context_df.reset_index(inplace=True)
        context_df = full_df[full_df.before.astype(str).isin(before_set)].merge(context_df, on=['sentence_id'],
                                                                                how='inner')
    return _create_features(context_df)


def default_row_selector(counter):
    def _default_row_selector(df):
        pattern = re.compile(r'^[a-z]+-[a-z]+$')
        return df[~df.before.astype(str).isin(counter) & ~df.before.map(lambda s: bool(pattern.match(str(s))))]

    return _default_row_selector


def _create_features(df):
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

    def is_zero_begin(s: str) -> bool:
        return s[0] == '0' if len(s) > 0 else False

    def is_dollar_begin(s: str) -> bool:
        return s[0] == '$' if len(s) > 0 else False

    def is_euro_begin(s: str) -> bool:
        return s[0] == '£' if len(s) > 0 else False

    def number_with_hyphen(s: str) -> bool:
        if len(s) == 0:
            return False
        else:
            return s[-1] == '-' and s[:-1].isdigit()

    url_char_set = {':', '/', '.', '?', '=', '-'}

    def like_url(s: str) -> bool:
        return all(t.isalnum() or t in url_char_set for t in s) and any(t in url_char_set for t in s)

    tel_char_set = {'(', ')', '-', ' '}

    def like_tel(s: str) -> bool:
        return all(t.isdigit() or t in tel_char_set for t in s)

    def has_month(s: str) -> bool:
        if not any(t.isdigit() for t in s):
            return False

        for mon in ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']:
            if mon.lower() in s.lower():
                return True
        return False

    def counter_total(d):
        return sum([sum(d[cls].values()) for cls in d.keys()])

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

    for i, (token_id, before, sentence) in tqdm(
            enumerate(zip(df.token_id, df.before.fillna(''), df.sentence_before))):
        doc = nlp('\t'.join(sentence))
        features['token_id'].append(token_id)
        features['length'].append(len(before.strip()))
        features['digit_length'].append(len([t for t in before.strip() if t.isdigit()]))
        features['upper_length'].append(len([t for t in before.strip() if t.isupper()]))
        features['lower_length'].append(len([t for t in before.strip() if t.islower()]))
        features['vowel_length'].append(len([t for t in before.lower().strip() if t in 'aeiou']))
        features['is_lower'].append(before.strip().islower())
        features['is_digit'].append(before.strip().isdigit())
        features['is_decimal'].append(before.strip().isdecimal())
        features['is_upper_begin'].append(is_upper_begin(before.strip()))
        features['is_upper_all'].append(all(t for t in before.strip() if t.isupper()))
        features['is_zero_begin'].append(is_zero_begin(before.strip()))
        features['is_dollar_begin'].append(is_dollar_begin(before.strip()))
        features['is_euro_begin'].append(is_euro_begin(before.strip()))
        features['has_space'].append(before.strip().islower() != before)
        features['like_url'].append(like_url(before.strip()))
        features['like_tel'].append(like_tel(before.strip()))
        features['has_http'].append(before.strip().startswith('http:') or before.strip().startswith('https:'))
        features['has_dotcom'].append('.com' in before.strip())
        features['has_month'].append(has_month(before))
        features['next_number'].append(get(sentence, token_id + 1).isdigit())
        features['prev_number'].append(get(sentence, token_id - 1).isdigit())
        features['has_ad_bc'].append(any(w in before.strip().lower() for w in ['b.c', ' bc', 'a.d', ' ad']))

        features['before_entity'].append(doc[token_id].ent_type if token_id > 0 else -100)
        features['prev_entity'].append(doc[token_id - 1].ent_type if token_id > 0 else -100)
        features['next_entity'].append(doc[token_id + 1].ent_type if token_id + 1 < len(doc) else -100)
        features['before_pos'].append(doc[token_id].pos if token_id > 0 else -100)
        features['prev_pos'].append(doc[token_id - 1].pos if token_id > 0 else -100)
        features['next_pos'].append(doc[token_id + 1].pos if token_id + 1 < len(doc) else -100)
        features['before_tag'].append(doc[token_id].tag if token_id > 0 else -100)
        features['prev_tag'].append(doc[token_id - 1].tag if token_id > 0 else -100)
        features['next_tag'].append(doc[token_id + 1].tag if token_id + 1 < len(doc) else -100)

    columns = list(features.keys())
    for column in columns:
        res.loc[:, column] = features[column]
    return res, columns, 'class'


@mem.cache
def build_model():
    with LoggingTimer(logger, "Load counter"):
        counter = read_counter(os.path.join(OUTPUT_PATH, 'counter-6-100.light.0-4.pkl'))
    with LoggingTimer(logger, "Load data frame"):
        df = default_dataframe(counter)

    row_selector = default_row_selector(counter)
    with LoggingTimer(logger, "Create features"):
        data, feature_columns, label_column = create_features(df, row_selector)
        data = data[data['class'] != 'PUNCT']
    X, y = data[feature_columns], data[label_column]
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.3, random_state=2, stratify=y)
    D_train = xgboost.DMatrix(X_train, label=y_train)
    D_valid = xgboost.DMatrix(X_valid, label=y_valid)
    params = {
        "objective": "multi:softmax",
        "eval_metric": "merror",
        "eta": 0.1,
        "max_depth": 10,
        'colsample_bylevel': 0.4,
        "num_class": len(set(y))
    }
    bst = xgboost.train(dtrain=D_train, num_boost_round=500, evals=[(D_train, 'train'), (D_valid, 'valid')],
                        params=params, early_stopping_rounds=10)
    return bst, encoder

@mem.cache
def load_prediction(test_file, counter):
    bst, encoder = build_model()
    df_test = read_test(test_file)
    counter = read_counter(counter)
    data, features, _, = create_features(df_test, default_row_selector(counter))
    X_test = data[features]
    D_test = xgboost.DMatrix(X_test)
    p_test = bst.predict(D_test)
    p_class = encoder.inverse_transform(p_test.astype(int))
    data['class'] = list(p_class)
    return data

if __name__ == '__main__':
    # Most stats are in 012-not-found.ipynb
    bst, encoder = build_model()
    joblib.dump(bst, os.path.join(WORKING_PATH, 'class_identifier.pkl'))
    joblib.dump(encoder, os.path.join(WORKING_PATH, 'class_encoder.pkl'))
