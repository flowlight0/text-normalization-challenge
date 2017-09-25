#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import os
import subprocess
import sys

from tqdm import tqdm


"""
Convert a format of additional datasets https://www.kaggle.com/google-nlu/text-normalization
"""


def convert_file(input_file_name: str, output_file_name: str):
    if input_file_name == output_file_name:
        raise ValueError('input_file_name must be different from output_file_name: '
                         '(input_file_name = {}, output_file_name = {})'.format(input_file_name, output_file_name))

    with open(input_file_name, 'r') as ifile, open(output_file_name, 'w', newline='') as ofile:
        writer = csv.writer(ofile, quoting=csv.QUOTE_NONNUMERIC)
        reader = csv.reader(ifile, delimiter='\t')
        writer.writerow(['sentence_id', 'token_id', 'class', 'before', 'after'])

        sentence_id = 0
        token_id = 0
        for i, row in tqdm(enumerate(reader)):
            assert len(row) == 3 or len(row) == 2
            if len(row) == 3:
                token_class: str = row[0]
                assert token_class != '<eos>'
                token_before: str = row[1]
                token_after: str = row[2]
                if token_after == 'sil' or token_after == '<self>':
                    token_after = token_before
            else:
                assert row[0] == '<eos>'
                assert row[1] == '<eos>'
                sentence_id += 1
                token_id = 0
                continue

            writer.writerow([sentence_id, token_id, token_class, token_before, token_after])
            token_id += 1


def main(input_file_name: str, output_file_name: str):
    input_file_zip_name = input_file_name + '.zip'
    output_file_zip_name = output_file_name + '.zip'

    if not os.path.exists(input_file_name):
        if not os.path.exists(input_file_zip_name):
            print('Cannot find an input file {}'.format(input_file_name), file=sys.stderr)
            return
        else:
            data_dir = os.path.dirname(input_file_name)
            subprocess.call(['unzip', input_file_zip_name, '-d', data_dir])
            convert_file(input_file_name, output_file_name)
            subprocess.call(['rm', input_file_name])
    else:
        convert_file(input_file_name, output_file_name)

if __name__ == '__main__':
    for i in range(100):
        ifile = 'data/input/output-{:05d}-of-00100'.format(i)
        ofile = ifile.replace('output', 'en')
        main(ifile, ofile)
