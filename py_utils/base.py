import glob
import os
import time
from logging import getLogger, StreamHandler, DEBUG, Formatter, Logger, FileHandler, INFO

INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input')
DATA_INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input/en_with_types')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/output')
WORKING_PATH = os.path.join(os.path.dirname(__file__), '../data/working')


def default_logger(caller_filename: str) -> Logger:
    logger = getLogger(caller_filename)
    log_fmt = Formatter('%(asctime)s %(name)s %(lineno)d [%(levelname)s] %(message)s')
    handler = StreamHandler()
    handler.setLevel(INFO)
    handler.setFormatter(log_fmt)
    logger.addHandler(handler)

    caller_dirname = os.path.dirname(caller_filename)
    caller_basename = os.path.basename(caller_filename)
    log_filename = os.path.join(caller_dirname, 'log', caller_basename + '.log')
    log_dirname = os.path.dirname(log_filename)
    if not os.path.exists(log_dirname):
        os.mkdir(log_dirname)

    handler = FileHandler(log_filename)
    handler.setLevel(DEBUG)
    handler.setFormatter(log_fmt)
    logger.addHandler(handler)

    logger.setLevel(DEBUG)
    logger.propagate = False
    return logger


class LoggingTimer:
    def __init__(self, logger: Logger, msg: str, logging_level=INFO):
        self.logger = logger
        self.msg = msg
        self.logging_level = logging_level
        self.start_time = 0
        self.elapsed_time = 0

    def __enter__(self):
        self.start_time = time.time()
        self.logger.log(self.logging_level, "Started measuring time (%s)", self.msg)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_time = time.time() - self.start_time
        if exc_type is None:
            self.logger.log(self.logging_level, "Finished measuring time (%s): %.1f [s]", self.msg, self.elapsed_time)
        return False


def generate_data_files(first: int, last: int):
    files = glob.glob(DATA_INPUT_PATH + '/en-000*-00100')
    filtered_basenames = ["en-{0:05d}-of-00100".format(i) for i in range(first, last + 1)]
    for file in files:
        if os.path.basename(file) not in filtered_basenames:
            continue
        yield file
