########################################################
'''
Example usages:
PYTHONPATH=. python py_models/000-baseline.py --input data/input/en_test.csv --counter data/output/counter-6-100.light.pkl  --output
PYTHONPATH=. python py_models/000-baseline.py --input data/input/en_with_types/en-00001-of-00100
--counter data/output/counter-6-100.light.pkl  --output data/working/en-00001-of-00100.000.csv
'''
########################################################
import argparse
import csv
from collections import defaultdict, Counter
from logging import INFO

import joblib
import pandas as pd
from num2words import num2words
from tqdm import tqdm

from py_models.base import default_logger, LoggingTimer


def add_most_frequent_words(counter: defaultdict):
    for before, d1 in counter.items():
        frequency = Counter()
        for cls, d2 in d1.items():
            for after, count in d2.items():
                frequency[after] += count
        d1['#most-frequent'] = frequency.most_common(1)[0][0]


def main(logger):
    logger.info("Started processing")
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--counter', type=str)
    parser.add_argument('--test', action='store_true', default=False)
    options = parser.parse_args()

    SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
    OTH = str.maketrans("፬", "4")

    def translate(s: str):
        s.translate(SUB)
        s.translate(SUP)
        s.translate(OTH)
        return s

    with LoggingTimer(logger, 'Load counter', INFO):
        counter = joblib.load(filename=options.counter)

    with LoggingTimer(logger, 'Add most frequent words', INFO):
        add_most_frequent_words(counter)

    sdict = {
        'km2': 'square kilometers',
        'km': 'kilometers',
        'kg': 'kilograms',
        'lb': 'pounds',
        'dr': 'doctor',
        'm²': 'square meters'
    }

    total = 0
    match = 0

    df = pd.read_csv(options.input).fillna("")
    ids = []
    afters = []

    for _, (sentence_id, token_id, before) in tqdm(enumerate(zip(df.sentence_id, df.token_id, df.before))):
        ids.append(str(sentence_id) + '_' + str(token_id))

        if before in counter:
            afters.append(counter[before]['#most-frequent'])
            match += 1
        else:
            if len(before) > 1:
                val = before.split(',')
                if len(val) == 2 and val[0].isdigit and val[1].isdigit:
                    before = ''.join(val)

            if before.isdigit():
                afters.append(num2words(float(translate(before))))
            elif len(before.split(' ')) > 1:
                val = before.split(' ')
                for i, v in enumerate(val):
                    if v in counter:
                        val[i] = counter[v]['#most-frequent']
                    elif v.isdigit():
                        val[i] = num2words(float(translate(v)))
                    elif v in sdict:
                        val[i] = sdict[v]
                afters.append(' '.join(val))
            else:
                afters.append(before)
        total += 1

    print('Total: {} Matched: {}'.format(total, match))

    if options.test:
        df_out = pd.DataFrame()
        df_out['id'] = ids
        df_out['after'] = afters
        df_out.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)
    else:
        df_out = pd.DataFrame()
        df_out['sentence_id'] = df.sentence_id
        df_out['token_id'] = df.token_id
        df_out['after'] = afters
        df_out.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)
    logger.info("Started processing")


if __name__ == '__main__':
    main(default_logger(__file__))
