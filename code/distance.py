from __future__ import annotations

from llm.configure import _DIRECTORY_ST_DIR, SentenceTransformerServerParams
from llm.core import check_alive
from llm.util import compute_distance

from sentence_transformers import SentenceTransformer
import random 
import time 
import requests
import glob
import json

def probe_st_servers():
    files = glob.glob(_DIRECTORY_ST_DIR + "/*.json")
    spll = []
    for file in files:
        with open(file, 'r') as file:
            data = json.load(file)
            spll.append(SentenceTransformerServerParams(**data))
    spll = list(set(spll))
    return [p for p in spll if check_alive(p)]


def find_st_server(randomized: bool = True):
    alive_servers = probe_st_servers()
    if len(alive_servers) == 0:
        return None
    if len(alive_servers) == 0:
        return None
    if randomized:
        return random.choice(alive_servers)
    return alive_servers[0]


def _generate_distance(left: str, right: str,  sparams: SentenceTransformerServerParams):
    url = f'http://127.0.0.1:{sparams.port}/generate/'
    payload = {'left': left, 'right': right}
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        # Get the generated text from the response
        generated_text = response.json().get('generated_text', '')
    else:
        raise ValueError(f"Failed to generate text from {url}. Status code: {response.status_code} \n {response}")
    return generated_text


def generate_distance(left: str, right: str, sparams: SentenceTransformerServerParams):
    for i in range(10):
        try:
            answer_text = _generate_distance(left, right, sparams)
        except Exception as e:
            print(e)
            if i > 3:
                print("sleeping for 3 sec")
                time.sleep(3)
            continue
        break
    return answer_text


def get_compute_distance_func():
    res = find_st_server(randomized=True)
    if res is not None:
        def _compute_dist(answer1: str, answer2: str):
            return generate_distance(answer1, answer2, res)
        return _compute_dist

    def _compute_dist_load_model(answer1: str, answer2: str):
        # default uses cpu, dont over complicate things. 
        model_s = SentenceTransformer('all-MiniLM-L6-v2')
        return compute_distance(answer1, answer2, model_s)
    return _compute_dist_load_model
