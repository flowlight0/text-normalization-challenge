import csv
import re

import pandas
from num2words import num2words

from py_models.not_found_class_identifier import load_prediction
from py_models.utils import default_options, digit_mapping, apply_transformation
from py_utils.base import default_logger
"""
Reused money transformer for converting cardinals
"""

def digit_transformer(s):
    return ' '.join(digit_mapping[c] for c in s if c.isdigit())


def numword_transformer(s):
    return s.replace('-', ' ').replace(',', '').replace(' and', '')


def unit_extractor(s):
    if s.strip().lower().split(' ')[0] in {'million', 'm'}:
        return ' million'
    if s.strip().lower().split(' ')[0] in {'billion', 'b', 'bn'}:
        return ' billion'
    if s.strip().lower().split(' ')[0] in {'trillion', 't'}:
        return ' trillion'
    return ''


def is_dollar(s):
    return any(t in s.lower() for t in {'$', 'usd', 'dollar'})


def is_euro(s):
    return any(t in s.lower() for t in {'€', 'eur'})


def is_pound(s):
    return any(t in s.lower() for t in {'£'})


def is_euro_pound_dollar(s):
    return is_dollar(s) or is_euro(s) or is_pound(s)


def get_digit_suffix(prefix, suffix):
    if is_euro(prefix) or is_euro(suffix):
        return 'euros'
    if is_pound(prefix) or is_pound(suffix):
        return 'pounds'
    if is_dollar(prefix) or is_dollar(suffix):
        return 'dollars'
    return prefix


def get_float_suffix(prefix, suffix):
    if is_euro(prefix) or is_euro(suffix):
        return 'cents'
    if is_pound(prefix) or is_pound(suffix):
        return 'pence'
    if is_dollar(prefix) or is_dollar(suffix):
        return 'cents'
    return suffix


def is_crore_ruppee(prefix, suffix):
    return 'rs' in prefix.lower() and 'cr' in suffix.lower()


def is_currency(s):
    return any(t in s.lower() for t in {'¥', 'yen', 'yuan', 'dkk', 'vnd', 'zar', 'dm'}) or s.startswith('rs')


def get_currency_suffix(s):
    s = s.lower()
    if '¥' in s or 'yen' in s:
        return 'yen'
    if 'yuan' in s:
        return 'yuan'
    if 'dkk' in s:
        return 'danish kroner'
    if 'vnd' in s:
        return 'vietnamese dongs'
    if 'zar' in s:
        return 'south african rands'
    if 'dm' in s:
        return 'german marks'
    if s.startswith('rs'):
        return 'rupees'
    return s


def float_transform(s):
    s = s.replace(',', '').replace(' ', '')
    if s.isdigit():
        return numword_transformer(num2words(float(s)))
    f = s.strip().split('.')
    if (len(f) == 1):
        print()
    assert (len(f) > 1)
    digit_part = numword_transformer(num2words(float(f[0])))
    float_part = ' '.join(digit_mapping[t] for t in f[1])
    if float_part == 'o':
        return digit_part
    return digit_part + ' point ' + float_part


def money_transformer(s):
    if all(not t in '0123456789' for t in s):
        return s
    prefix = s[:re.search(r'[0-9]', s).start(0)]
    body = s[len(prefix):re.search(r'[0-9,\. ]+', s).end(0)]
    suffix = s[len(prefix) + len(body):].strip()

    prefix = prefix.strip()
    body = body.strip().replace(',', '').replace(' ', '')
    suffix = suffix.strip()
    if is_euro_pound_dollar(prefix) or is_euro_pound_dollar(suffix):
        unit = unit_extractor(suffix)
        digit_suffix = get_digit_suffix(prefix, suffix)
        float_suffix = get_float_suffix(prefix, suffix)
        if body.isdigit():
            return numword_transformer(num2words(float(body))) + unit + ' {}'.format(digit_suffix)
        elif unit != '':
            return float_transform(body) + unit + ' {}'.format(digit_suffix)
        else:
            f = body.strip().split('.')
            while len(f[1]) < 2:
                f[1] += '0'
            digit_part = numword_transformer(num2words(float(f[0])))
            float_part = numword_transformer(num2words(float(f[1])))
            res = digit_part + ' {}'.format(digit_suffix) if digit_part != 'zero' else ''
            res += ' and ' if (digit_part != 'zero' and float_part != 'zero') else ''
            res += float_part + ' {}'.format(float_suffix) if float_part != 'zero' else ''
            return res
    if is_crore_ruppee(prefix, suffix):
        unit = unit_extractor(suffix)
        digit_suffix = 'crore rupees'
        if body.isdigit():
            return numword_transformer(num2words(float(body))) + unit + ' {}'.format(digit_suffix)
        else:
            return float_transform(body) + unit + ' {}'.format(digit_suffix)
    if is_currency(prefix) or is_currency(suffix):
        unit = unit_extractor(suffix)
        digit_suffix = get_currency_suffix(prefix) if is_currency(prefix) else get_currency_suffix(suffix)
        if body.isdigit():
            return numword_transformer(num2words(float(body))) + unit + ' {}'.format(digit_suffix)
        else:
            return float_transform(body) + unit + ' {}'.format(digit_suffix)

    s = s.replace(',', '')
    pattern = re.compile(r'^[0-9,\. ]+$')
    return ' '.join(t if not pattern.match(t) else float_transform(t) for t in s.split(' '))


def main():
    options = default_options()
    data = load_prediction(options.test_file, options.counter)
    data = data[data['class'] == 'CARDINAL']
    data['after'] = data.before.map(money_transformer).values
    logger.info("Data.shape: {}".format(data.shape))
    print(data)
    df_pred = apply_transformation(data, options)
    df_pred_old = pandas.read_csv(options.input)
    logger.info("Changed: %f", float((df_pred.after != df_pred_old.after).sum()))
    print(df_pred[df_pred.after != df_pred_old.after])
    df_pred.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    # TODO: 9781467111010
    logger = default_logger(__file__)
    main()
