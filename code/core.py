from __future__ import annotations

import numpy as np

from llm.configure import _DIRECTORY_DIR, _STUB_DIR, SentenceTransformerServerParams, ServerParams

from typing import Union, Callable, Any
import requests
import glob
import json
import attr
import random 
import openai
import llm.configure as _
from logging import Logger
from functools import partial
from llm.util import write 
import time
from nltk.tokenize import sent_tokenize
from sklearn.metrics.pairwise import cosine_similarity
import re
from typing import Literal

_MAX_REPEAT = 50 

@attr.define(kw_only=True)
class BotBase:
    model: Literal[
        'blenderbot', 'flant5_large', 'flant5_xxl', 'gpt2_xl', 'gptj',
        'dialogpt', 'gpt_neo', 'zephyr_7b', 'llama_7b', 'llama_13b',
        'llama_7b_4bit', 'llama_13b_4bit', 'llama3_8b', 'llama_70b_4bit',
        'gpt_35'
    ] = attr.field(
        validator=attr.validators.in_([
            'blenderbot', 'flant5_large', 'flant5_xxl', 'gpt2_xl', 'gptj',
            'dialogpt', 'gpt_neo', 'zephyr_7b', 'llama_7b', 'llama_13b',
            'llama_7b_4bit', 'llama_13b_4bit', 'llama3_8b', 'llama_70b_4bit',
            'gpt_35'
        ])
    )
    logger: Logger | None = attr.field(default=None)
    max_length: int = attr.field(default=800)
    maybe_write_log: Callable[[str], None] = attr.field(init=False)
    response_func: Callable[[str, str], str] = attr.field(init=False)
    

    def __attrs_post_init__(self):
        # handle logger first. 
        self.maybe_write_log = partial(write, logger=self.logger)

        # Assign the function based on the value of `questioner`
        if self.model == 'gpt_35':
            self.response_func = partial(call_gpt, logger=self.logger, max_length=self.max_length)
        else: 
            sparams= find_llm_server(self.model)    
            # call_server('how is your mother (you need to teach me English)', "", sparams=mmm)
            self.response_func = partial(
                call_server, sparams=sparams, logger=self.logger, max_length=self.max_length
            )


def _sleep_func(attempted: int, logger: Logger | None):
    _write = partial(write, logger=logger) 
    if attempted > 5 and attempted < 30:
        _write("sleeping for 10 sec")
        print("sleeping for 10 sec")
        time.sleep(10)
    elif attempted >= 30:
        _write("sleeping for 180 sec")
        print("sleeping for 180 sec")
        time.sleep(180)    

def _call_gpt(
    message_or_prompt: str, 
    system_content: str, 
    max_length: int = 800, 
    logger: Logger | None  = None, 
):
    _ = partial(write, logger=logger) 
    message_or_prompt = f"{message_or_prompt}"
    completion = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_content},
            {"role": "user", "content": message_or_prompt}
        ]
    )
    generated_text = completion.choices[0].message["content"] if "content" in completion.choices[0].message else "Text extraction error"
    limited_text = generated_text[:max_length]
    return limited_text

def call_gpt(
    message_or_prompt: str, 
    system_content: str, 
    max_length: int = 800, 
    logger: Logger | None  = None, 
    sleep_func: Callable[[int, Logger|None], None] = _sleep_func,
):
    _write = partial(write, logger=logger)
    for j in range(_MAX_REPEAT):
        try:
            question = _call_gpt(
                message_or_prompt=message_or_prompt,  
                system_content=system_content,
                max_length= max_length, 
                logger=logger
            )
        except Exception as e:
            print(e)
            _write(f"{e}")
            sleep_func(j, logger)
            continue
        break
    return question

def _call_server(
    message_or_prompt: str, 
    system_content: str,
    sparams: ServerParams, 
    max_length: int = 800, 
    logger: Logger | None  = None, 
):
    _ = partial(write, logger=logger) 
    
    url = f'http://127.0.0.1:{sparams.port}/generate/'
    message_or_prompt = f"{message_or_prompt} "

    payload = {'text': message_or_prompt}
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        # Get the generated text from the response
        completion_questioner_model = response.json().get('generated_text', '')
    else:
        raise ValueError(f"Failed to generate text from {url}. Status code: {response.status_code} \n {response}")

    # Post-processing to filter out prompt repetitions and ensure uniqueness
    if completion_questioner_model.startswith(message_or_prompt):
        completion_questioner_model = completion_questioner_model[len(message_or_prompt):]

    if len(completion_questioner_model) > max_length:
        completion_questioner_model = completion_questioner_model[:max_length]

    # Note that we will need to ask domain specific questioner to do post-processing. 
    return completion_questioner_model

def call_server(
    message_or_prompt: str, 
    system_content: str,
    sparams: ServerParams, 
    max_length: int = 800, 
    logger: Logger | None  = None, 
    sleep_func: Callable[[int, Logger|None], None] = _sleep_func,
):
    _write = partial(write, logger=logger)
    for j in range(_MAX_REPEAT):
        try:
            question = _call_server(
                message_or_prompt=message_or_prompt,  
                system_content=system_content,
                max_length= max_length, 
                sparams=sparams, 
                logger=logger
            )
        except Exception as e:
            print(e)
            _write(f"{e}")
            sleep_func(j, logger)
            continue
        break
    return question

    

def check_alive(params: Union[ServerParams, SentenceTransformerServerParams]):
    url = f'http://127.0.0.1:{params.port}/heartbeat/'
    try:
        response = requests.get(url)
    except:
        return False
    if response.status_code == 200:
        if not isinstance(params, ServerParams):
            return True
        # then also need to double check model name
        model_name = response.json().get('model_name', '')
        if model_name == params.model_name:
            return True
        return False
    return False


def probe_servers():
    files = glob.glob(_DIRECTORY_DIR + "/*.json")
    files += glob.glob(_STUB_DIR + "/*.json")
    spll = []
    for file in files:
        with open(file, 'r') as file:
            data = json.load(file)
            # device does not matter. 
            spll.append(attr.evolve(ServerParams(**data), device='na'))
    spll = list(set(spll))
    return [p for p in spll if check_alive(p)]


def find_llm_server(model_name, randomized: bool =True):
    alive_servers = probe_servers()
    matched_servers = [c for c in alive_servers if c.model_name == model_name]
    if len(matched_servers) == 0:
        return None
    if randomized:
        return random.choice(matched_servers)
    return matched_servers[0]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))
