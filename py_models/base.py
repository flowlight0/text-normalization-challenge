import os
import time
from logging import getLogger, StreamHandler, DEBUG, Formatter, Logger

INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input')
DATA_INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input/en_with_types')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/output')
WORKING_PATH = os.path.join(os.path.dirname(__file__), '../data/working')


def default_logger(filename: str) -> Logger:
    logger = getLogger(filename)
    handler = StreamHandler()
    handler.setLevel(DEBUG)
    handler.setFormatter(Formatter('%(asctime)s %(name)s %(lineno)d [%(levelname)s] %(message)s'))
    logger.setLevel(DEBUG)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


class LoggingTimer:
    def __init__(self, logger: Logger, msg: str, logging_level=DEBUG):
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
