#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv
import sys


def transform_file(input_file_name: str, output_file_name: str):
    if input_file_name == output_file_name:
        raise ValueError('input_file_name must be different from output_file_name: '
                         '(input_file_name = {}, output_file_name = {})'.format(input_file_name, output_file_name))

    with open(input_file_name, 'r') as ifile, open(output_file_name, 'w', newline='') as ofile:
        writer = csv.writer(ofile, quoting=csv.QUOTE_NONNUMERIC)
        reader = csv.reader(ifile)
        header = next(reader)
        writer.writerow(['sentence_id', 'token_id', 'class', 'before', 'after'])

        sentence_id = 0
        token_id = 0
        for row in reader:
            assert len(row) == 3

            token_class: str = row[0]
            if token_class == '<eos>':
                sentence_id += 1
                token_id = 0
                continue

            token_before: str = row[1]
            token_after: str = row[2]
            if token_after == 'sil' or token_after == '<self>':
                token_after = token_before

            writer.writerow([sentence_id, token_id, token_class, token_before, token_after])
            token_id += 1


if __name__ == '__main__':
    transform_file(sys.argv[1], sys.argv[2])
