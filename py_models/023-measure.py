import csv
import re

import pandas
from num2words import num2words

from py_models.not_found_class_identifier import load_prediction
from py_models.utils import default_options, apply_transformation, digit_mapping
from py_utils.base import default_logger

# mainly from https://www.kaggle.com/alvira12/class-wise-processing-lb-0-992-new-dataset

dict_m = {'"': 'inches', "'": 'feet', 'km/s': 'kilometers per second', 'AU': 'units', 'BAR': 'bars',
          'CM': 'centimeters', 'mm': 'millimeters', 'FT': 'feet', 'G': 'grams',
          'GAL': 'gallons', 'GB': 'gigabytes', 'GHZ': 'gigahertz', 'HA': 'hectares', 'HP': 'horsepower', 'HZ': 'hertz',
          'KM': 'kilometers', 'km3': 'cubic kilometers',
          'KA': 'kilo amperes', 'KB': 'kilobytes', 'KG': 'kilograms', 'KHZ': 'kilohertz', 'KM²': 'square kilometers',
          'KT': 'knots', 'KV': 'kilo volts', 'M': 'meters',
          'KM2': 'square kilometers', 'Kw': 'kilowatts', 'KWH': 'kilo watt hours', 'LB': 'pounds', 'LBS': 'pounds',
          'MA': 'mega amperes', 'MB': 'megabytes',
          'KW': 'kilowatts', 'MPH': 'miles per hour', 'MS': 'milliseconds', 'MV': 'milli volts', 'kJ': 'kilojoules',
          'km/h': 'kilometers per hour', 'V': 'volts',
          'M2': 'square meters', 'M3': 'cubic meters', 'MW': 'megawatts', 'M²': 'square meters', 'M³': 'cubic meters',
          'OZ': 'ounces', 'MHZ': 'megahertz', 'MI': 'miles',
          'MB/S': 'megabytes per second', 'MG': 'milligrams', 'ML': 'milliliters', 'YD': 'yards', 'au': 'units',
          'bar': 'bars', 'cm': 'centimeters', 'ft': 'feet', 'g': 'grams',
          'gal': 'gallons', 'gb': 'gigabytes', 'ghz': 'gigahertz', 'ha': 'hectares', 'hp': 'horsepower', 'hz': 'hertz',
          'kWh': 'kilo watt hours', 'ka': 'kilo amperes', 'kb': 'kilobytes',
          'kg': 'kilograms', 'khz': 'kilohertz', 'km': 'kilometers', 'km2': 'square kilometers',
          'km²': 'square kilometers', 'kt': 'knots', 'kv': 'kilo volts', 'kw': 'kilowatts',
          'lb': 'pounds', 'lbs': 'pounds', 'm': 'meters', 'm2': 'square meters', 'm3': 'cubic meters',
          'ma': 'mega amperes', 'mb': 'megabytes', 'mb/s': 'megabytes per second',
          'mg': 'milligrams', 'mhz': 'megahertz', 'mi': 'miles', 'ml': 'milliliters', 'mph': 'miles per hour',
          'ms': 'milliseconds', 'mv': 'milli volts', 'mw': 'megawatts', 'm²': 'square meters',
          'm³': 'cubic meters', 'oz': 'ounces', 'v': 'volts', 'yd': 'yards', 'µg': 'micrograms', 'ΜG': 'micrograms',
          'kg/m3': 'kilograms per meter cube',
          '%': 'percent',
          'Ω': 'ohms',
          'sq mi': 'square miles',
          'sq ft': 'square feet',
          'mi²': 'square miles',
          'kHz': 'kilohertz',
          'hrs': 'hours',
          's': 'second',
          'h': 'hour',
          'ch': 'chains',
          'μc': 'micro coulombs',
          'MHz': 'megahertz',
          'GHz': 'gigahertz',
          'cm2': 'square centimeter',
          'cc': 'c c',
          'db': 'decibels',
          'dB': 'decibels'
          }

def numword_transformer(s):
    return s.replace('-', ' ').replace(',', '').replace(' and', '')

def transform_measure_float(s):
    s = s.replace(',', '').replace(' ', '')
    if s.isdigit():
        return numword_transformer(num2words(float(s)))
    f = s.strip().split('.')
    if (len(f) == 1):
        print(f)
    assert (len(f) > 1)
    digit_part = numword_transformer(num2words(float(f[0])))
    float_part = ' '.join(digit_mapping[t] for t in f[1])
    float_part = 'zero' if float_part == 'o' else float_part
    return digit_part + ' point ' + float_part


def transform_measure_unit(unit):
    def transform_unit_(unit):
        return dict_m[unit] if unit in dict_m else unit

    unit = unit.strip()
    if unit.startswith('/'):
        unit = unit[1:]
        return 'per ' + transform_unit_(unit)
    elif '/' in unit and len(unit.split('/')) == 2:
        numer = unit.split('/')[0].strip()
        denom = unit.split('/')[1].strip()
        return transform_unit_(numer) + " per " + transform_unit_(denom)
    else:
        return transform_unit_(unit)


def measure_transformer(s):
    pattern = re.compile(r'^(-?)([0-9][0-9\., -]*)(.*)$')
    matches = pattern.fullmatch(s.strip())
    if pattern.match(s):
        sign = matches.group(1)
        number = matches.group(2)
        unit = transform_measure_unit(matches.group(3).strip())
        if sign == '':
            return transform_measure_float(number) + ' ' + unit
        else:
            return 'minus ' + transform_measure_float(number) + ' ' + unit
    return s


def main():
    options = default_options()
    data = load_prediction(options.test_file, options.counter)
    data = data[data['class'] == 'MEASURE']
    data['after'] = data.before.map(measure_transformer).values
    logger.info("Data.shape: {}".format(data.shape))
    print(data)
    df_pred = apply_transformation(data, options)
    df_pred_old = pandas.read_csv(options.input)
    logger.info("Changed: %f", float((df_pred.after != df_pred_old.after).sum()))
    print(df_pred[df_pred.after != df_pred_old.after])
    df_pred.to_csv(options.output, index=False, quoting=csv.QUOTE_NONNUMERIC)


if __name__ == '__main__':
    logger = default_logger(__file__)
    main()
