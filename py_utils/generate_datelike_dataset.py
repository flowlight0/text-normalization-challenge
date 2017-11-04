import argparse
import itertools
from multiprocessing.pool import Pool

import joblib
import pandas
from tqdm import tqdm

from py_utils.base import generate_data_files

def run(args):
    assert(len(args) == 2)
    input_file = args[0],
    index = args[1]

    df: pandas.DataFrame = pandas.read_csv(input_file)
    counter = joblib.load()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--first', type=int, default=1)
    parser.add_argument('--last', type=int, default=2)
    parser.add_argument('--counter_path', '-c', type=str)
    options = parser.parse_args()

    pool = Pool()
    zipped_iter = zip(generate_data_files(options.first, options.last), itertools.count(options.first))
    for i, (dir, file) in tqdm(enumerate(pool.map(func=, iterable=zipped_iter, chunksize=1))):
        pass



if __name__ == '__main__':
    main()
