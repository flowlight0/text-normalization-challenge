#!/usr/bin/env bash

set -ex

source activate tnc
TEST=data/input/en_test_2.csv
COUNTER=data/output/counter-6-100.light.0-4.pkl

if [ ! -e data/output/000_2.csv ]; then
PYTHONPATH=. python py_models/000-baseline.py --input ${TEST} --output data/output/000_2.csv --counter ${COUNTER} --test
fi

if [ ! -e data/output/001_2.csv ]; then
PYTHONPATH=. python py_models/001-electronic_transformation.py --input data/output/000_2.csv --output data/output/001_2.csv
fi

if [ ! -e data/output/003_2.csv ]; then
PYTHONPATH=. python py_models/003-hyphen.py --input data/output/001_2.csv --output data/output/003_2.csv --test_file ${TEST}
fi

if [ ! -e data/output/006_2.csv ]; then
PYTHONPATH=. python py_models/006-colon.py --input data/output/003_2.csv --output data/output/006_2.csv --test_file ${TEST}
fi

if [ ! -e data/working/en-00000-of-00100.000_2.csv ]; then
PYTHONPATH=. python py_models/000-baseline.py --input data/input/en_with_types/en-00000-of-00100 --output data/working/en-00000-of-00100.000_2.csv --counter ${COUNTER}
fi

if [ ! -e data/working/en-00001-of-00100.000_2.csv ]; then
PYTHONPATH=. python py_models/000-baseline.py --input data/input/en_with_types/en-00001-of-00100 --output data/working/en-00001-of-00100.000_2.csv --counter ${COUNTER}
fi

if [ ! -e data/output/007_2.csv ]; then
PYTHONPATH=. python py_models/007-datelike-cardinal.py --input data/output/006_2.csv --output data/output/007_2.csv \
--test_file ${TEST} --counter ${COUNTER}
fi

if [ ! -e data/output/008_2.csv ]; then
PYTHONPATH=. python py_models/008-digit-szero.py --input data/output/007_2.csv --output data/output/008_2.csv \
--test_file ${TEST} --counter ${COUNTER}
fi

if [ ! -e data/output/009_2.csv ]; then
PYTHONPATH=. python py_models/009-digit-snonzero.py --input data/output/008_2.csv --output data/output/009_2.csv \
--test_file ${TEST} --counter ${COUNTER}
fi

if [ ! -e data/output/010_2.csv ]; then
PYTHONPATH=. python py_models/010-roman.py --input data/output/009_2.csv --output data/output/010_2.csv \
--test_file ${TEST} --counter ${COUNTER}
fi

if [ ! -e data/output/011_2.csv ]; then
PYTHONPATH=. python py_models/011-letter.py --input data/output/010_2.csv --output data/output/011_2.csv \
--test_file ${TEST} --counter ${COUNTER}
fi

if [ ! -e data/output/012_2.csv ]; then
PYTHONPATH=. python py_models/012-plain-hyphen.py --input data/output/011_2.csv --output data/output/012_2.csv
fi

if [ ! -e data/output/013_2.csv ]; then
PYTHONPATH=. python py_models/013-plain-hyphen_v2.py --input data/output/011_2.csv --output data/output/013_2.csv
fi

if [ ! -e data/output/014_2.csv ]; then
PYTHONPATH=. python py_models/014-plain-hyphen_v3.py --input data/output/011_2.csv --output data/output/014_2.csv
fi

if [ ! -e data/output/015_2.csv ]; then
PYTHONPATH=. python py_models/015-plain-hyphen_v4.py --input data/output/011_2.csv --output data/output/015_2.csv
fi

if [ ! -e data/output/016_2.csv ]; then
PYTHONPATH=. python py_models/016-letter.py --input data/output/011_2.csv --counter ${COUNTER} --test_file ${TEST} \
--output data/output/016_2.csv
fi

if [ ! -e data/output/017_2.csv ]; then
PYTHONPATH=. python py_models/017-letter_v2.py --input data/output/011_2.csv --counter ${COUNTER} --test_file ${TEST} \
--output data/output/017_2.csv
fi

if [ ! -e data/output/018_2.csv ]; then
PYTHONPATH=. python py_models/018-electronic.py --input data/output/017_2.csv --counter ${COUNTER} --test_file ${TEST} \
--output data/output/018_2.csv
fi

if [ ! -e data/output/019_2.csv ]; then
PYTHONPATH=. python py_models/019-telephone.py --input data/output/018_2.csv --counter ${COUNTER} --test_file ${TEST} \
--output data/output/019_2.csv
fi

if [ ! -e data/output/020_2.csv ]; then
PYTHONPATH=. python py_models/020-digit.py --input data/output/019_2.csv --counter ${COUNTER} --test_file ${TEST} \
--output data/output/020_2.csv
fi

if [ ! -e data/output/021_2.csv ]; then
PYTHONPATH=. python py_models/021-money.py --input data/output/020_2.csv --counter ${COUNTER} --test_file ${TEST} \
--output data/output/021_2.csv
fi

if [ ! -e data/output/022_2.csv ]; then
PYTHONPATH=. python py_models/022-cardinal.py --input data/output/021_2.csv --counter ${COUNTER} --test_file ${TEST} \
--output data/output/022_2.csv
fi

if [ ! -e data/output/023_2.csv ]; then
PYTHONPATH=. python py_models/023-measure.py --input data/output/022_2.csv --counter ${COUNTER} --test_file ${TEST} \
--output data/output/023_2.csv
fi



#if [ ! -e data/output/018_2.csv ]; then
#PYTHONPATH=. python py_models/018-date.py --input data/output/017_2.csv --counter ${COUNTER} --test_file ${TEST} \
#--output data/output/018_2.csv
#fi

