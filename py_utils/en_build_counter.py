import argparse
import gc
import glob
import os
from collections import defaultdict

import joblib
import pandas as pd
from tqdm import tqdm

from py_models.base import DATA_INPUT_PATH, OUTPUT_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--begin', type=int)
    parser.add_argument('--end', type=int)
    options = parser.parse_args()

    skip_files = ["en-{0:%05d}-00100".format(i) for i in range(options.begin, options.end)]
    print("Skip ", skip_files)

    res = defaultdict(lambda _ : defaultdict(lambda _ : defaultdict(int)))
    files = glob.glob(DATA_INPUT_PATH + '/en-000*-00100')
    for file in files:
        if os.path.basename(file) in skip_files:
            continue

        print("Started reading {}".format(file))
        df: pd.DataFrame = pd.read_csv(file).fillna("")
        for i, (before, after, cls) in tqdm(enumerate(zip(df.before, df.after, df['class']))):
            res[before][cls][after] += 1
        gc.collect()

    joblib.dump(value=res, filename=os.path.join(OUTPUT_PATH, 'counter-{}-{}.pkl'))

if __name__ == '__main__':
    main()