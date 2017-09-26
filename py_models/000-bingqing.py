########################################################
'''
READ MY COMMENT BELOW
'''
########################################################
import csv
import gc
import glob
import operator
import os
from collections import defaultdict

import joblib
import pandas as pd
from num2words import num2words
from tqdm import tqdm

INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input')
DATA_INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input/en_with_types')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/output')

SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
OTH = str.maketrans("፬", "4")

print('Train start...')

res = defaultdict(dict)


def read_dataframe(df: pd.DataFrame):
    global res
    for i, (before, after) in tqdm(enumerate(zip(df.before, df.after))):
        dic = res[before]
        if after not in dic:
            dic[after] = 1
        else:
            dic[after] += 1


files = glob.glob(DATA_INPUT_PATH + '/en-000*-00100-small')
for file in files:
    if os.path.basename(file) == 'en-00000-of-00100':
        continue
    print("Started reading {}".format(file))
    read_dataframe(pd.read_csv(file).fillna(""))
    gc.collect()
joblib.dump(value=res, filename=os.path.join(OUTPUT_PATH, 'counter.pkl'))

sdict = {
    'km2': 'square kilometers',
    'km': 'kilometers',
    'kg': 'kilograms',
    'lb': 'pounds',
    'dr': 'doctor',
    'm²': 'square meters'
}

total = 0
changes = 0

df_test = pd.read_csv(os.path.join(INPUT_PATH, 'en_test.csv')).fillna("")
ids = []
afters = []

for _, (sentence_id, token_id, before) in tqdm(enumerate(zip(df_test.sentence_id, df_test.token_id, df_test.before))):
    ids.append(str(sentence_id) + '_' + str(token_id))

    if before in res:
        after = sorted(res[before].items(), key=operator.itemgetter(1), reverse=True)
        afters.append(after[0][0])
        changes += 1
    else:
        if len(before) > 1:
            val = before.split(',')
            if len(val) == 2 and val[0].isdigit and val[1].isdigit:
                before = ''.join(val)

        if before.isdigit():
            after = before.translate(SUB)
            after = after.translate(SUP)
            after = after.translate(OTH)
            afters.append(after)
            changes += 1
        elif len(before.split(' ')) > 1:
            val = before.split(' ')
            for i, v in enumerate(val):
                if v in res:
                    val[i] = sorted(res[v].items(), key=operator.itemgetter(1), reverse=True)[0][0]
                elif v.isdigit():
                    after = v.translate(SUB)
                    after = after.translate(SUP)
                    after = after.translate(OTH)
                    val[i] = num2words(float(after))
                elif v in sdict:
                    val[i] = sdict[v]
            afters.append(' '.join(val))
            changes += 1
        else:
            afters.append(before)
    total += 1

df_out = pd.DataFrame()
df_out['id'] = ids
df_out['after'] = afters
df_out.to_csv(os.path.join(OUTPUT_PATH, 'baseline_ext_en.csv'), index=False, quoting=csv.QUOTE_NONNUMERIC)
print('Total: {} Changed: {}'.format(total, changes))