import argparse
import gc
import glob
import os
from collections import defaultdict, Counter

import joblib
import pandas as pd
from tqdm import tqdm

from py_models.base import DATA_INPUT_PATH, OUTPUT_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--first', type=int)
    parser.add_argument('--last', type=int)
    options = parser.parse_args()

    use_files = ["en-{0:05d}-of-00100".format(i) for i in range(options.first, options.last + 1)]
    print("Use ", use_files)

    res = defaultdict(dict)
    files = glob.glob(DATA_INPUT_PATH + '/en-000*-00100')
    for file in files:
        if os.path.basename(file) not in use_files:
            continue

        print("Started reading {}".format(file))
        df: pd.DataFrame = pd.read_csv(file).fillna("")
        for i, (before, after, cls) in tqdm(enumerate(zip(df.before, df.after, df['class']))):
            before_dict = res[before]
            if cls not in before_dict:
                before_dict[cls] = Counter()
            before_dict[cls][after] += 1
        gc.collect()

    joblib.dump(value=res, filename=os.path.join(OUTPUT_PATH, 'counter-{}-{}.pkl'.format(options.first, options.last)))

if __name__ == '__main__':
    main()
