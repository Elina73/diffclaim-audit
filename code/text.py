# TODO: this mostly copies from utils.text.  
# need to refactor the structure of the files. 

import random
import string
from datetime import datetime 
import logging 
import os
import sys
import secrets
import socket

def rnd_str(size=10):
    characters = string.ascii_letters + string.digits
    random_string = "".join(random.choice(characters) for _ in range(size))
    return random_string


def timed_rnd_str(size: int = 10):
    return f'{datetime.now().strftime("%Y-%m-%d %H:%M")}_{rnd_str(size=size)}'


def get_print_func(verbose: bool):
    if verbose:
        return print
    def _no_opt(*arg, **kwargs):
        return
    return _no_opt

# this log dir is usable only in medical school; 
# TODO: make the logging usable across different machines.  
# (need to do that for v machines. )

LOG_DIR = '/home/yliu4/scratch/log'

def get_log_dir():
    if socket.gethostname().startswith("bmidb0"):
        return '/home/yinan/workspace/ml_code2/log'
    elif socket.gethostname().startswith("gpu007"):
        return LOG_DIR
    # gpu at lambda. 
    return '/home/ubuntu/store-llm-data/log'

def get_logger(suffix:str = None): 
    print("new version")
    logger = logging.getLogger('ml.llm')
    logger.setLevel(logging.INFO)  # Set the base logging level

    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
            
    
    current_time = datetime.now()
    suffix = suffix or "_"
    random_str = secrets.token_hex(4)  # Generates a hex string, 4 bytes = 8 hex chars
    filename = f"logfile_{current_time.strftime('%Y-%m-%d_%H-%M-%S')}_{random_str}{suffix}.log"

    file_handler = logging.FileHandler(os.path.join(get_log_dir(), filename)) 
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # in case things default to root logger. 
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)

    return logger 


def get_logger_with_filename(filename: str, group: str = "default", suffix: str = "html"): 
    print(f"creating log; {filename=}")
    logger = logging.getLogger('ml.llm')
    logger.setLevel(logging.INFO)  # Set the base logging level

    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    logdir = os.path.join(LOG_DIR, group, filename)
    #logdir = os.path.join(get_log_dir(), group, filename)
    os.makedirs(logdir, exist_ok=True)
    filename = os.path.join(logdir, f"log.{suffix}")     
    file_handler = logging.FileHandler(filename) 
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # in case things default to root logger. 
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)

    return logger 
