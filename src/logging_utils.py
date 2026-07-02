import logging
from src.settings import LOGGING_CONFIG

def get_logger(name):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, LOGGING_CONFIG.get('level', 'INFO')))
    handler = logging.StreamHandler()
    formatter = logging.Formatter(LOGGING_CONFIG.get('fmt'), datefmt=LOGGING_CONFIG.get('datefmt'))
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
