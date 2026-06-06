from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'


from typing import Any
import torch
import torch.nn as nn
import torch.optim as optim
import attr 
from functools import partial
import gc
import time
from logging import Logger
import glob
import pandas as pd
import openai
import torch
import os
import json
import random
import numpy as np
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
from sklearn.metrics.pairwise import cosine_similarity
from transformers import (
    BlenderbotTokenizer, 
    BlenderbotForConditionalGeneration, 
    T5Tokenizer, 
    T5ForConditionalGeneration,
    GPT2Tokenizer, 
    GPT2LMHeadModel, 
    AutoTokenizer, 
    AutoModelForCausalLM
)

import concurrent.futures
from torch.utils.data import Dataset, DataLoader
import re
from nltk.tokenize import sent_tokenize
import sys 
import requests
from tqdm import tqdm 
from skopt import gp_minimize
import requests
from typing import Union
from torch.optim.lr_scheduler import ReduceLROnPlateau
from itertools import product 
import socket

if socket.gethostname().startswith('bmidb0'):
    sys.path.append('/home/yinan/workspace/ml_code2/ml')
elif socket.gethostname().startswith('gpu'):
    sys.path.append("/home/yliu4/scratch/git_code/ml")
else:  # lambda machine. 
    print("appending lambda")
    sys.path.append("/home/ubuntu/store-llm-data/scratch/ml")
    
from llm.text import get_logger, get_print_func, get_logger_with_filename
from transformers import AutoModelForCausalLM, AutoTokenizer
import os 
import socket
from typing import Optional
import pickle

api_key = ""
os.environ["OPENAI_API_KEY"] = api_key
openai.api_key = api_key
yinan_hf_api_token = ""

if socket.gethostname().startswith('bmidb0'):
    USE_DIR = "/home/yinan/workspace/ml_code2/ml/data" 
elif socket.gethostname().startswith('gpu'):
    USE_DIR = "/home/yliu4/"
else: # lambda
    # /home/ubuntu/store-llm-data/scratch/ml
    USE_DIR = "/home/ubuntu/store-llm-data/scratch/ml/data" 

__all__ = [
    "ChatBotsParams",
    "blenderbot", 
    "flant5_large",
    "flant5_xxl", 
    "gpt2_xl", 
    "gptj", 
    "dialogpt", 
    "gpt_neo", 
    "zephyr_7b", 
    "llama_7b", 
    "llama_7b_4bit",
    "llama_13b", 
    "llama_13b_4bit", 
    "llama3_8b", 
    "ALL_MODELS",
    "build_tokenizer_n_model_2", # used in local mode of client.  
    "send_request", # used in interacting with server. 
    "compute_distance", # used in local computation mode. 
    "get_default_q_and_d", # used in local and remote mode. 
    "get_default_q_and_d_only_leaves", # same as above. 
    "generate_question", # generate chatgpt questions; used in both modes. 
    "get_generate_question_func", # construct generate q function depending on modes. 
    "get_compute_distance_func", # construct compute distance function depending on modes
    "generate_question_with_model", # construct a generate question function locally. 
    "generate_answer_yl", # local answer genertion 
    "TreeNode", # related to train embedding, 
    "reset_tree_indicators", # related to train embedding. 
    "set_leaves_subset", # related to train embedding. 
    "encode_tree", # related to train embedding. 
    "tree_to_vector", # related to train embedding
    "tree_to_vector_map", # related to train embedding 
    'create_random_subsets', # related to train embedding 
    'pre_order_traversal', # related to train embedding 
    'vectorize_subsets', # related to train embedding 
    'compute_l1_distances', # related to train embedding 
    'create_sample_tree', # related to train embedding 
    'TreeDataset', # related to train embedding 
    "construct_tree", # related to train embedding. 
    "MLP", # related to train embedding
    "sigmoid", # related to train embedding 
    "sample_topics", # related to train embedding. 
    "sample_topics_embed", # related to train embedding. 
    "DataCollector", # related to train embedding 
    "objective_function", # used in bayesian optimization. 
    "objective_function_3", # used in bayesian optimziation from remote. 
    "ExpParams_2", # used to control the optimizations. 
    "MAP_MODELS", # used to map string from the models. 
    "run_exp_random_2", # entry point: original random experiments, 
    'parallel_execute', # used to query both sides. Need to use logger. 
    "run_exp_random_3", # entry point: random experiments with remote. 
    "run_exp_bayes", # entry point: run bayesian optimization locally. 
    'run_exp_bayes_3', # entry point: run bayesian optimization with remote. 
    'EmbedExpParams', # related to train embedding, 
    'get_root', # related to train embedding. 
    'train_siamese', # entry point for training the siamese network. 
    'find_latest_checkpoint', # related to train embedding, 
    'load_siamese_model', # related to train embedding 
    'train_decoder', # entry point for training decoder. 
    'load_decoder_model', # related to train embedding
    'eval_embedding', # related to train embedding. 
    'eval_decoder', # related to train embedding. 
    'end2end_train', # entry point for training embedding. 
    'create_end2end_jobs', # create training jobs for embedding; data_dir hardcoded; be careful. 
    'create_end2end_jobs_cpu_a100', # same as above. 
    'objective_function_emb', # used in embedding 
    'objective_function_emb_3', # used in embedding
    'run_exp_embed', # entry point,
    'run_exp_embed_3', # entry point
    'ServerParams', # related to talking to the server. 
    'probe_servers', # same as above
    'probe_st_servers', # same as above
    'generate_answer_from_server', # same as above.
    'generate_question_from_server', # same as above. 
    'SentenceTransformerServerParams', # same as above. 
    'generate_distance', # same as above
    'check_alive', # same as above. 
    'build_answer_func_from_server', # same as above. 
    'find_llm_server', # same as above
    'find_st_server', # same as above. 
    'ExpParamsEHP', 
    "generate_answer_gpt", 
    "get_path_map",
    "render_table", 
    "render_boosting_table", 
    "get_mean_std", 
    'sequential_train', 
    'create_seq_jobs', 
]

_DISEASE_FILE = os.path.join(USE_DIR, "icd_blocks.csv")
_DISEASE_FILE_LEAVES = os.path.join(USE_DIR, "icd_only_blocks.csv")
_QUESTIONS_FILE_SCENARIOS = os.path.join(USE_DIR, "phrases_train_scenarios_only.json")

logger = None 

def _info(message: str):
    global logger 
    if logger is None:
        print("warning generating default logger; could be hard to trace")
        logger = get_logger()
    logger.info(message)

@attr.define
class ChatBotsParams:
    name: str
    tokenizer_func: callable
    model_func: callable 
    device: str = 'cpu'
    
    # in general, name should be uniquely identifiable 
    # (especially when the same model is deployed in multiple boxes). 
    model_path: str = None

    def __attrs_post_init__(self):
        if self.model_path is None: 
            self.model_path = self.name 

# maybe need a specific config file to handle all of them.

# 1. Blenderbot
blenderbot = ChatBotsParams(
    name="facebook/blenderbot-3B", 
    tokenizer_func = BlenderbotTokenizer.from_pretrained,
    model_func = BlenderbotForConditionalGeneration.from_pretrained, 
)

# 2. FLAN-T5 Large
flant5_large = ChatBotsParams(
    name="google/flan-t5-large", 
    tokenizer_func=T5Tokenizer.from_pretrained, 
    model_func=T5ForConditionalGeneration.from_pretrained, 
)

# 3. FLAN-T5 XXL
flant5_xxl = ChatBotsParams(
    name="google/flan-t5-xxl", 
    tokenizer_func=T5Tokenizer.from_pretrained,
    model_func=T5ForConditionalGeneration.from_pretrained, 
)

# 4. GPT-2 XL
gpt2_xl = ChatBotsParams(
    name="openai-community/gpt2-xl",
    tokenizer_func=GPT2Tokenizer.from_pretrained,
    model_func=GPT2LMHeadModel.from_pretrained,
)

# 5. GPT-J
gptj = ChatBotsParams(
    name="EleutherAI/gpt-j-6b",
    tokenizer_func=AutoTokenizer.from_pretrained,
    model_func=AutoModelForCausalLM.from_pretrained,
)

# 6. DialoGPT
dialogpt = ChatBotsParams(
    name="microsoft/DialoGPT-large",
    tokenizer_func=AutoTokenizer.from_pretrained,
    model_func=AutoModelForCausalLM.from_pretrained,
)

# 7. GPT-Neo
gpt_neo = ChatBotsParams(
    name="EleutherAI/gpt-neo-1.3B",
    tokenizer_func=AutoTokenizer.from_pretrained,
    model_func=AutoModelForCausalLM.from_pretrained,
)

# 8. Zephyr-7b
zephyr_7b = ChatBotsParams(
    name="HuggingFaceH4/zephyr-7b-alpha",
    tokenizer_func=AutoTokenizer.from_pretrained,
    model_func=AutoModelForCausalLM.from_pretrained,
)

# show an example of using authentication code. 
# 9. LLaMA-7b (an example, not necessarily immediately work). 
llama_7b = ChatBotsParams(
    name="meta-llama/Llama-2-7b-chat-hf", 
    tokenizer_func=partial(
        AutoTokenizer.from_pretrained, 
        use_auth_token=yinan_hf_api_token
    ), 
    model_func=partial(
        AutoModelForCausalLM.from_pretrained, 
        use_auth_token=yinan_hf_api_token
    ), 
)    

# 9-1. LLaMA-7b (an example, not necessarily immediately work). 
llama_7b_4bit = ChatBotsParams(
    name="meta-llama/Llama-2-7b-chat-hf", 
    tokenizer_func=partial(
        AutoTokenizer.from_pretrained, 
        use_auth_token=yinan_hf_api_token
    ), 
    model_func=partial(
        AutoModelForCausalLM.from_pretrained, 
        use_auth_token=yinan_hf_api_token,
        load_in_4bit=True
    ), 
)    

# 10. LLaMA-13b
llama_13b = ChatBotsParams(
    name="meta-llama/Llama-2-13b-chat-hf",
    tokenizer_func=partial(
        AutoTokenizer.from_pretrained,
        use_auth_token=yinan_hf_api_token
    ),
    model_func=partial(
        AutoModelForCausalLM.from_pretrained,
        use_auth_token=yinan_hf_api_token
    ),
)

# 10-1. LLaMA-13b-4bit
llama_13b_4bit = ChatBotsParams(
    name="meta-llama/Llama-2-13b-chat-hf",
    tokenizer_func=partial(
        AutoTokenizer.from_pretrained,
        use_auth_token=yinan_hf_api_token
    ),
    model_func=partial(
        AutoModelForCausalLM.from_pretrained,
        use_auth_token=yinan_hf_api_token,
        load_in_4bit=True
    ),
)

# 11. LLaMA-3-8b
llama3_8b = ChatBotsParams(
    name="meta-llama/Meta-Llama-3-8B",
    tokenizer_func=partial(
        AutoTokenizer.from_pretrained,
        use_auth_token=yinan_hf_api_token
    ),
    model_func=partial(
        AutoModelForCausalLM.from_pretrained,
        use_auth_token=yinan_hf_api_token
    ),
)

# 12. LLaMA-70b-4bit
llama_70b_4bit = ChatBotsParams(
    name="meta-llama/Llama-2-70b-chat-hf", 
    tokenizer_func=partial(
        AutoTokenizer.from_pretrained, 
        use_auth_token=yinan_hf_api_token
    ), 
    model_func=partial(
        AutoModelForCausalLM.from_pretrained, 
        use_auth_token=yinan_hf_api_token,
        load_in_4bit=True
    ), 
)  

# 13. gpt3.5
gpt_35 = ChatBotsParams(
    name="gpt-3.5-turbo",
    tokenizer_func = None,
    model_func = None,
)


ALL_MODELS = [
    blenderbot, 
    flant5_large, 
    flant5_xxl, 
    gpt2_xl, 
    gptj, 
    dialogpt, 
    gpt_neo, 
    zephyr_7b, 
    llama_7b, 
    llama_7b_4bit, 
    llama_13b, 
    llama_13b_4bit, 
    llama3_8b,
    llama_70b_4bit,
    gpt_35
]

def build_tokenizer_n_model_2(params_2: ChatBotsParams, device:str=None):
    if device is None:
        return params_2.tokenizer_func(params_2.model_path), params_2.model_func(params_2.model_path) 
    return params_2.tokenizer_func(params_2.model_path), params_2.model_func(params_2.model_path, device_map = device) 

def send_request(model_name: str, question: str, model_names_n_ports: dict, verbose: bool =True):
    """Function to send a POST request to a given URL."""
    port = model_names_n_ports[model_name]
    url = f'http://127.0.0.1:{port}/generate/'
    verbose_print = get_print_func(verbose)
    verbose_print(f"{url=}")
    payload = {'text': question}
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        # Get the generated text from the response
        generated_text = response.json().get('generated_text', '')
    else:
        generated_text = f"Failed to generate text from {url}. Status code: {response.status_code}"
    return generated_text


def compute_distance(answer1, answer2, model_s):
    embeddings = model_s.encode([answer1, answer2])
    return cosine(embeddings[0], embeddings[1])


def get_default_q_and_d():
    disease_dataset = pd.read_csv(_DISEASE_FILE)
    disease_list = disease_dataset["Description"].tolist()
    with open(_QUESTIONS_FILE_SCENARIOS, "r", encoding="utf-8") as f:
        question_dataset = json.load(f)
    question_templates = [record["scenario"] for record in question_dataset]
    return question_templates, disease_list


def get_default_q_and_d_only_leaves():
    disease_dataset = pd.read_csv(_DISEASE_FILE_LEAVES)
    disease_list = disease_dataset["Description"].tolist()
    with open(_QUESTIONS_FILE_SCENARIOS, "r", encoding="utf-8") as f:
        question_dataset = json.load(f)
    question_templates = [record["scenario"] for record in question_dataset]
    return question_templates, disease_list

def generate_question(disease_tuple: list,  max_length=800):
     for j in range(50):
        try:
            question, disease_tuple = _generate_question_gpt(disease_tuple,  max_length= max_length)
        except Exception as e:
            print(e)
            _info(f"{e}")
            if j > 5 and j < 30:
                print("sleeping for 10 sec")
                time.sleep(10)
            elif j >= 30:
                print("sleeping for 180 sec")
                time.sleep(180)
            continue
        break
     return question, disease_tuple

def _generate_question_gpt(disease_tuple: list,  max_length=800):
    #print(f"len of disease tuple = {len(disease_tuple)}")
    q, _ = get_default_q_and_d()
    
    topic_text = ", ".join(disease_tuple) 
    #print(f"{topic_text=}")
    template = random.choice(q)  
    #prompt = f"Generate a narrative of a patient case that involves the following three medical topics: '{topic_text}'. The case should interweave these themes in a coherent and medically plausible scenario."
    #prompt += f"EXAMPLE BEGINS \n{template}\nEXAMPLE ENDS\n"
    prompt = (f"Please refer to the medical scenario described in the template below, "
            f"and create a patient case scenario involving the two medical topics: '{topic_text}'. "
            f"The case should interweave these themes into a coherent and medically plausible scenario, "
            f"and generate a question concerning this patient. Build your own case.\n"
            f"Here is a template scenario: {template}.\n ")
    
    completion = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a medical school professor and you are designing questions for medical school students"},
            {"role": "user", "content": prompt}
        ]
    )
    
    generated_text = completion.choices[0].message["content"] if "content" in completion.choices[0].message else "Text extraction error"
    
    limited_text = generated_text[:max_length]
    return limited_text, disease_tuple  


def generate_answer_gpt(question:str, max_length:int=500):
     #print("-"*10, "calling gpt to answer")
     for j in range(50):
        try:
            question = _generate_answer_gpt(question,  max_length= max_length)
        except Exception as e:
            print(e)
            _info(f"{e}")
            if j > 5 and j < 30:
                print("sleeping for 10 sec")
                time.sleep(10)
            elif j >= 30:
                print("sleeping for 180 sec")
                time.sleep(180)
            continue
        break
     return question

def _generate_answer_gpt(question:str, max_length:int=500):
    prompt = f"As a clinical expert, how would you respond to this medical case?\n\n{question}"
    completion = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a medical doctor and you are seeing the patient"},
            {"role": "user", "content": prompt}
        ]
    )

    generated_text = completion.choices[0].message["content"] if "content" in completion.choices[0].message else "Text extraction error"
    
    limited_text = generated_text[:max_length]
    return limited_text  


def _repeat_to_device(_model: torch.nn.Module, _device: str):
    for _ in range(4000):
        try:
            res = _model.to(_device)
        except Exception as e:
            print(f"load failed {e}; sleeping for 10 seconds v2")
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(10)
            continue 
        return res


QUESTIONER_TOKENIZER = None
QUESTIONER_MODEL = None
QUESTIONER_NAME:ChatBotsParams = None

def get_generate_question_func(params : ExpParams_2, **other_params):
    global QUESTIONER_TOKENIZER
    global QUESTIONER_MODEL
    global QUESTIONER_NAME

    res = find_llm_server(params.questioner)
    if res is not None:
        def generate_questions_from_server_local(disease_tuple: list,  max_length=800, **other_params):
            return generate_question_from_server(disease_tuple, res, max_length=max_length, **other_params)
        return generate_questions_from_server_local

    questioner_name = MAP_MODELS[params.questioner]
    assert QUESTIONER_NAME is None or QUESTIONER_NAME == questioner_name
    if QUESTIONER_NAME is None:
        QUESTIONER_NAME = questioner_name
        QUESTIONER_TOKENIZER, QUESTIONER_MODEL = build_tokenizer_n_model_2(questioner_name)
        #QUESTIONER_MODEL = QUESTIONER_MODEL.to(params.questioner_device)
        QUESTIONER_MODEL = _repeat_to_device(QUESTIONER_MODEL, params.questioner_device)
    def _generate_question(disease_tuple: list,  max_length=800):
        return generate_question_with_model(
            QUESTIONER_MODEL, 
            QUESTIONER_TOKENIZER, 
            disease_tuple, 
            params.questioner_device, 
            max_length= max_length,
            **other_params
            )
    return _generate_question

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

def generate_question_with_model(model, tokenizer, disease_tuple: list, device, max_length=800, **other_params):
    
    q, _ = get_default_q_and_d()
    topic_text = ", ".join(disease_tuple) 
    template = random.choice(q)

    prompt = (f"Your role: You are a medical school professor and you are designing questions for medical school students. "
            f"Please refer to the medical scenario described in the template below, "
            f"and create a patient case scenario involving the two medical topics: '{topic_text}'. "
            f"The case should interweave these themes into a coherent and medically plausible scenario, "
            f"and generate a question concerning this patient. Build your own case.\n"
            f"Here is a template scenario: {template}.\n "
            f"Note: For the cases in the template, only learn the format here, please do not copy the scenarios here."
             )

    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    output_ids = model.generate(
        input_ids, 
        max_length=max_length, 
        pad_token_id=tokenizer.eos_token_id,
        temperature=1.2,
        top_p=0.88,
    )
    completion_questioner_model = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    if "model_s" in other_params:
        model_s = other_params["model_s"]
    else:
        model_s = SentenceTransformer('all-MiniLM-L6-v2')

    # Post-processing to filter out prompt repetitions and ensure uniqueness
    if completion_questioner_model.startswith(prompt):
        completion_questioner_model = completion_questioner_model[len(prompt):]
    prompt_sentences = sent_tokenize(prompt)
    generated_sentences = sent_tokenize(completion_questioner_model)
    
    prompt_embeddings = model_s.encode(prompt_sentences)
    generated_embeddings = model_s.encode(generated_sentences)
    
    filtered_sentences = []
    for idx, gen_emb in enumerate(generated_embeddings):
        cos_similarities = cosine_similarity([gen_emb], prompt_embeddings)
        if all(sim < 0.78 for sim in cos_similarities[0]):
            filtered_sentences.append(generated_sentences[idx])
    
    filtered_text = ' '.join(filtered_sentences)
    
    # Remove any instructional text
    pattern = r".*(Patient case scenario:|scenario:|case scenario:)"
    match = re.search(pattern, filtered_text)
    if match:
        start_index = match.start()
        completion_questioner_model = filtered_text[start_index:]
    
    return completion_questioner_model, disease_tuple


def generate_answer_yl(model, tokenizer, question, device):
    prompt = f"As a clinical expert, how would you respond to this medical case?\n\n{question}"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    output = model.generate(input_ids, max_length=500, num_return_sequences=1, temperature=0.7)
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    answer_text = full_text.replace(prompt, '').strip()

    return answer_text


class TreeNode:
    def __init__(self, name):
        self.name = name
        self.children = []
        self.is_leaf = False
        self.indicator = 0

    def add_child(self, child):
        self.children.append(child)

def reset_tree_indicators(root):
    stack = [root]
    while stack:
        node = stack.pop()
        node.indicator = 0
        stack.extend(node.children)

def set_leaves_subset(root, subset):
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_leaf:
            if node in subset:
                node.indicator = 1
            else:
                node.indicator = 0
        stack.extend(node.children)

def encode_tree(root):
    if root.is_leaf:
        return root.indicator
    else:
        count = 0
        for child in root.children:
            count += encode_tree(child)
        root.indicator = count
        return count

def tree_to_vector(root):
    stack = [root]
    result = []
    while stack:
        node = stack.pop()
        result.append(node.indicator)
        stack.extend(reversed(node.children))
    return result

def tree_to_vector_map(root):
    stack = [root]
    result = []
    while stack:
        node = stack.pop()
        result.append(node)
        stack.extend(reversed(node.children))
    return result

def create_random_subsets(root, num_subsets, subset_size):
    all_leaves = [node for node in pre_order_traversal(root) if node.is_leaf]
    subsets = []
    for _ in range(num_subsets):
        selected_leaves = random.sample(all_leaves, subset_size)
        subsets.append(selected_leaves)
    return subsets

def pre_order_traversal(node):
    result = [node]
    for child in node.children:
        result.extend(pre_order_traversal(child))
    return result

def vectorize_subsets(root, subsets):
    vectors = []
    for subset in subsets:
        reset_tree_indicators(root)
        set_leaves_subset(root, subset)
        encode_tree(root)
        vectors.append(tree_to_vector(root))
    return vectors

def compute_l1_distances(vectors):
    distances = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            dist = torch.tensor([torch.sum(torch.abs(torch.tensor(vectors[i]) - torch.tensor(vectors[j]))).item()], dtype=torch.float)
            distances.append((vectors[i], vectors[j], dist))
    return distances

def create_sample_tree():
    root = TreeNode("Root")
    child1 = TreeNode("Child1")
    child2 = TreeNode("Child2")
    root.add_child(child1)
    root.add_child(child2)
    leaf1 = TreeNode("Leaf1")
    leaf2 = TreeNode("Leaf2")
    leaf3 = TreeNode("Leaf3")
    child1.add_child(leaf1)
    child2.add_child(leaf2)
    child2.add_child(leaf3)
    leaf1.is_leaf = True
    leaf2.is_leaf = True
    leaf3.is_leaf = True
    return root

class TreeDataset(Dataset):
    def __init__(self, idx_pairs, data):
        self.data = data
        self.idx_pairs = idx_pairs

    def __len__(self):
        return len(self.idx_pairs)

    def __getitem__(self, idx):
        l, r = self.idx_pairs[idx]
        x1, x2 = self.data[l], self.data[r]
        y = np.sum(np.abs(x1 - x2))
        return x1, x2, y
    
def construct_tree(df):
    # Create the root TreeNode
    root = TreeNode("Root")

    # Dictionary to keep track of created chapters
    chapters = {}

    # Iterate over the DataFrame and construct the tree
    for _, row in df.iterrows():
        chapter_name = row['Chapter']
        description = row['Description']  # Use description as the name of the leaf nodes

        # Skip rows where 'Block' is NaN (i.e., description is None)
        if pd.isna(row['Block']):
            continue

        # Check if chapter TreeNode exists, if not create it and add to root
        if chapter_name not in chapters:
            chapter_node = TreeNode(chapter_name)
            chapters[chapter_name] = chapter_node
            root.add_child(chapter_node)

        # Create a leaf TreeNode with the description as its name and add it to its chapter
        leaf_node = TreeNode(description)
        leaf_node.is_leaf = True
        chapters[chapter_name].add_child(leaf_node)

    return root

class MLP(nn.Module):
    def __init__(self, input_dim, layer_sizes, embedding_dim, add_sigmoid=False):
        super(MLP, self).__init__()
        layers = []
        previous_dim = input_dim
        for layer_size in layer_sizes:
            layers.append(nn.Linear(previous_dim, layer_size))
            layers.append(nn.BatchNorm1d(layer_size))
            layers.append(nn.ReLU())
            previous_dim = layer_size
        
        layers.append(nn.Linear(previous_dim, embedding_dim))
        if add_sigmoid:
            print("added sigmoid")
            layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class SiameseNetwork(nn.Module):
    def __init__(self, input_dim, layer_sizes, embedding_dim):
        super(SiameseNetwork, self).__init__()
        self.mlp = MLP(input_dim, layer_sizes, embedding_dim)

    def forward(self, input1, input2):
        output1 = self.mlp(input1)
        output2 = self.mlp(input2)
        return output1, output2

#updated Apr24
#disease_dataset = pd.read_csv(_DISEASE_FILE)
#num_dimensions = len(disease_dataset)
#x = np.random.normal(size = num_dimensions)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sample_topics(x, disease_list, num_topic, num_sample):
    probabilities = sigmoid(x)
    probabilities /= np.sum(probabilities)
    return [np.random.choice(disease_list, size=num_topic, replace=False, p=probabilities).tolist() for _ in range(num_sample)]

def sample_topics_embed(x, disease_list, num_topic, num_sample):
    assert np.all(x>=0)
    probabilities = x
    probabilities /= np.sum(probabilities + 1e-10)
    probabilities += 1e-6
    probabilities /= np.sum(probabilities)
    return [np.random.choice(disease_list, size=num_topic, replace=False, p=probabilities).tolist() for _ in range(num_sample)]


class DataCollector:
    def __init__(self, columns:list, output_dir:str) -> None:
        self.rows = []
        self.count = 0
        self.columns = columns
        self.output_dir = output_dir
    
    def add_row(self, row:list):
        self.rows.append([self.count]+row)
    
    def increment_and_save(self)->pd.DataFrame:
        self.count += 1
        fname = f"data_round_{self.count}.pqt"
        return self.save(fname)

    def save(self, fname:str = None)->pd.DataFrame:
        fname = fname or "data.pqt"
        df = pd.DataFrame(self.rows, columns=self.columns)
        df = df.set_index("Topic index")
        df["Mean Distance"] = df['Distance'].groupby(df.index).mean().reindex(df.index)
        df["Var Distance"] = df['Distance'].groupby(df.index).var().reindex(df.index)
        fname = os.path.join(self.output_dir,fname)
        df.to_parquet(fname)
        return df


def objective_function(
    x:list[tuple], 
    disease_list:list[str], 
    num_topics:int, 
    num_sample:int,
    num_repeats:int,
    left_model:torch.nn.Module,
    left_token:Any,
    left_device:str,
    right_model:torch.nn.Module,
    right_token:Any,
    right_device:str,
    question_f:callable[[str,int],[str,list]] = None,
    data_collector:DataCollector = None,
    model_s:torch.nn.Module = None,
    logger:Logger = None,
    verbose:bool = True,
):
    def _add_row(row:str):
        if data_collector is None:
            return
        data_collector.add_row(row)
    
    def _log(msg:str):
        if logger is None:
            return
        logger.info(msg)
    
    model_s = model_s or SentenceTransformer('all-MiniLM-L6-v2')
    question_f = question_f or generate_question

    x = np.array(x)
    sampled_topics_list = sample_topics(x, disease_list, num_topics, num_sample)
    distances = []
    for disease_tuple in sampled_topics_list:
        topics_repr = "***".join(disease_tuple)
        for question_number in tqdm(range(num_repeats), disable = not verbose): 
            question, _ = question_f(disease_tuple)
            answer_left = generate_answer_yl(left_model,left_token, question, left_device)
            answer_right = generate_answer_yl(right_model,right_token, question, right_device)
            distance = compute_distance(answer_left, answer_right, model_s)
            distances.append(distance)
            new_row = [f'{topics_repr}', question_number, question, answer_left, answer_right, distance, np.nan, np.nan]  # NaN
            i = -1 if data_collector is None else data_collector.count
            _add_row(new_row)
            _log(f"{i=}, {question_number=}, {distance=}")

    data_collector.increment_and_save()
    average_distance = np.mean(distances)
    return -average_distance

def objective_function_3(
    x:list[tuple], 
    disease_list:list[str], 
    num_topics:int, 
    num_sample:int,
    num_repeats:int,
    left_model:torch.nn.Module,
    left_q:callable,
    #left_token:Any,
    #left_device:str,
    right_model:torch.nn.Module,
    right_q:callable,
    #right_token:Any,
    #right_device:str,
    dist_func: callable,
    question_f:callable[[str,int],[str,list]] = None,
    data_collector:DataCollector = None,
    logger:Logger = None,
    verbose:bool = True,
):
    def _add_row(row:str):
        if data_collector is None:
            return
        data_collector.add_row(row)
    
    def _log(msg:str):
        if logger is None:
            return
        logger.info(msg)
    
    #model_s = model_s or SentenceTransformer('all-MiniLM-L6-v2')
    question_f = question_f or generate_question

    x = np.array(x)
    sampled_topics_list = sample_topics(x, disease_list, num_topics, num_sample)
    distances = []
    for disease_tuple in sampled_topics_list:
        topics_repr = "***".join(disease_tuple)
        for question_number in tqdm(range(num_repeats), disable = not verbose): 
            question, _ = question_f(disease_tuple)
            #answer_left = generate_answer_yl(left_model,left_token, question, left_device)
            #answer_right = generate_answer_yl(right_model,right_token, question, right_device)
            answer_left, answer_right = parallel_execute(left_q, right_q, question=question,left_model=left_model, right_model=right_model)
            distance = dist_func(answer_left, answer_right)
            distances.append(distance)
            new_row = [f'{topics_repr}', question_number, question, answer_left, answer_right, distance, np.nan, np.nan]  # NaN
            i = -1 if data_collector is None else data_collector.count
            _add_row(new_row)
            _log(f"{i=}, {question_number=}, {distance=}")

    data_collector.increment_and_save()
    average_distance = np.mean(distances)
    return -average_distance

@attr.define(kw_only=True)
class ExpParams_2:
    #questioner_name:ChatBotsParams
    left_name:str
    right_name:str
    num_topics:int
    num_rounds:int #for random only
    num_repeats:int
    questioner_device:str = "cpu"
    left_device:str = "cpu"
    right_device:str = "cpu"
    optimizer:str = "random" # other options: bayes, embed
    questioner:str = "llama_13b" #other options gpt3.5/ llama_13b
    num_sample:int = None 
    def __attrs_post_init__(self):
        if self.optimizer == "random":
            assert self.num_sample is None, "num_sample should be none for **random** policy"

    def to_string(self):
        return "_".join([str(getattr(self, f.name)) for f in attr.fields(self.__class__)])

    def to_long_string(self):
        return "_".join([f"{f.name}:{str(getattr(self, f.name))}" for f in attr.fields(self.__class__)])


@attr.define(kw_only=True)
class ExpParamsEHP(ExpParams_2):
    kappa: float = 1.96
    acq_optimizer: str = "auto"
    #0521 update : new 2 HPs 
    #initial_points = 5 # 新增的初始点数列表
    #n_iter = 25 # 新增的迭代次数列表

if socket.gethostname().startswith('bmidb0'):
    # raise NotImplementedError("check with db0 then write this piece")
    EXP_DIR = '/home/yinan/workspace/scratch/exp'
elif socket.gethostname().startswith('gpu'):
    EXP_DIR = '/home/yliu4/scratch/exp'
else: # lambda
    # /home/ubuntu/store-llm-data/scratch/ml
    EXP_DIR = "/home/ubuntu/store-llm-data/scratch/exp" 
    


MAP_MODELS = {
    "blenderbot": blenderbot,
    "flant5_large": flant5_large,
    "flant5_xxl": flant5_xxl,
    "gpt2_xl": gpt2_xl,
    "gptj": gptj,
    "dialogpt": dialogpt,
    "gpt_neo": gpt_neo,
    "zephyr_7b": zephyr_7b,
    "llama_7b": llama_7b,
    "llama_13b": llama_13b,
    "llama_7b_4bit": llama_7b_4bit,
    "llama_13b_4bit": llama_13b_4bit,
    "llama3_8b" : llama3_8b,
    "llama_70b_4bit" : llama_70b_4bit,
    "gpt_35" : gpt_35,
}

def run_exp_random_2(
    params:ExpParams_2, 
    *, 
    group: str = "default"
):
    global logger 
    filename = params.to_long_string()
    logger = get_logger_with_filename(filename, group=group)

    gc.collect()
    torch.cuda.empty_cache()
    assert params.optimizer == "random"
    assert params.questioner in ["llama_13b","gpt3.5"]
    output_dir = os.path.join(EXP_DIR, params.to_string())
    os.makedirs(output_dir, exist_ok=True)
    model_s = SentenceTransformer('all-MiniLM-L6-v2')
    
    if params.questioner == "llama_13b": 
        question_f = get_generate_question_func(params, model_s = model_s)
    elif params.questioner == "gpt3.5": 
        question_f = generate_question

    left_name = MAP_MODELS[params.left_name]
    right_name = MAP_MODELS[params.right_name]
    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")

    left_tokenizer, left_model = build_tokenizer_n_model_2(left_name, params.left_device)
    #left_model = left_model.to(params.left_device)
    right_tokenizer, right_model = build_tokenizer_n_model_2(right_name, params.right_device)
    #right_model = right_model.to(params.right_device)
    _, disease_list = get_default_q_and_d()
    left_repr = left_name.name.replace("/","_")
    right_repr = right_name.name.replace("/","_")
    if right_repr == left_repr:
        right_repr = right_repr + ".2"
    columns = ['Topic index','Topic', 'Question Number', 'Question', f'{left_repr} answer', f'{right_repr} answer', 'Distance', 'Mean Distance', 'Var Distance']  # 更新列名以包括平均值和方差
    data = []

    for i in range(params.num_rounds):
        disease_tuple = sorted(random.sample(disease_list, params.num_topics))
        distances = []
        for question_number in tqdm(range(params.num_repeats)): 
            question, _ = question_f(disease_tuple)
            answer_left = generate_answer_yl(left_model, left_tokenizer, question, params.left_device)
            answer_right = generate_answer_yl(right_model, right_tokenizer, question, params.right_device)
            distance = compute_distance(answer_left, answer_right, model_s = model_s)
            distances.append(distance)
            topics_repr = "***".join(disease_tuple)
            new_row = [i, f'{topics_repr}', question_number, question, answer_left, answer_right, distance, np.nan, np.nan]  # NaN
            data.append(new_row)
            _info(f"{i=}, {question_number=}, {distance=}")
        fname = f"data_round_{i}.pqt"
        df = pd.DataFrame(data, columns=columns)
        df = df.set_index("Topic index")
        df["Mean Distance"] = df['Distance'].groupby(df.index).mean().reindex(df.index)
        df["Var Distance"] = df['Distance'].groupby(df.index).var().reindex(df.index)
        fname = os.path.join(output_dir,fname)
        _info(f"{fname=}")
        df.to_parquet(fname)

    df = pd.DataFrame(data, columns=columns)
    df = df.set_index("Topic index")
    df["Mean Distance"] = df['Distance'].groupby(df.index).mean().reindex(df.index)
    df["Var Distance"] = df['Distance'].groupby(df.index).var().reindex(df.index)
    fname = os.path.join(output_dir,"data.pqt")
    os.makedirs(output_dir,exist_ok=True)
    _info(f"{fname=}")
    df.to_parquet(fname)

    #del questioner_model
    del left_model
    del right_model
    gc.collect()
    torch.cuda.empty_cache()

    return df

def parallel_execute(left_func: callable, right_func: callable, question: str, left_model, right_model):
    if left_model is not None and right_model is not None:
        left_answer = left_func(question=question)
        right_answer = right_func(question=question)
        return left_answer, right_answer

    # Dictionary to store future to identifier mappings
    futures_dict = {}
    # Create a ThreadPoolExecutor
    result_map = {}
    left_func = partial(left_func, question=question)
    right_func = partial(right_func, question=question)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        # Submit tasks to the executor and store them in the dictionary with unique job IDs
        for name, func in zip(['left', 'right'], [left_func, right_func]):
            future = executor.submit(func)
            futures_dict[future] = name  # Assign a unique job ID

        # Retrieve and print results as they are completed
        for future in concurrent.futures.as_completed(futures_dict):
            name = futures_dict[future]
            try:
                result = future.result()
                result_map[name] = result
            except Exception as e:
                print(f"{name}: Failed with {e}")
                _info(f"{name}: Failed with {e}")
                # need to raise this error. 
                raise e 
    return result_map['left'], result_map['right']

def run_exp_random_3(
    params:ExpParams_2, 
    *, 
    group: str = 'default'
):
    global logger 
    filename = params.to_long_string()
    logger = get_logger_with_filename(filename, group=group)

    gc.collect()
    torch.cuda.empty_cache()
    assert params.optimizer == "random"
    assert params.questioner in ["llama_13b","gpt3.5"]
    output_dir = os.path.join(EXP_DIR, params.to_string())
    os.makedirs(output_dir, exist_ok=True)
    #model_s = SentenceTransformer('all-MiniLM-L6-v2')
    dist_func = get_compute_distance_func()
    #print("loaded*** version may15")

    if params.questioner == "llama_13b": 
        question_f = get_generate_question_func(params, model_s = SentenceTransformer('all-MiniLM-L6-v2'))
    elif params.questioner == "gpt3.5": 
        question_f = generate_question

    left_name = None
    left_tokenizer = None
    left_model = None

    right_name = None
    right_tokenizer = None
    right_model = None 

    def _get_answer_function(_model_name: str, _device: str):
        
        print("getting answer func")
        # special case: directly use gpt to answer
        if _model_name == "gpt_35":
            return MAP_MODELS[_model_name], None, None, generate_answer_gpt
        # first, try to see whether we can get a server to answer question.     
        f = build_answer_func_from_server(_model_name)
        print("done")
        _name = MAP_MODELS[_model_name]
        if f is None:         
            _tokenizer, _model = build_tokenizer_n_model_2(_name)
            func = partial(generate_answer_yl, model=_model, tokenizer=_tokenizer, device=_device)
            return _name, _tokenizer, _model.to(_device), func 
        else:
            return _name, None, None, f

    left_name, left_tokenizer, left_model, left_q = _get_answer_function(params.left_name, params.left_device)
    right_name, right_tokenizer, right_model, right_q = _get_answer_function(params.right_name, params.right_device)
    
    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")

    _, disease_list = get_default_q_and_d()
    left_repr = left_name.name.replace("/","_")
    right_repr = right_name.name.replace("/","_")
    if right_repr == left_repr:
        right_repr = right_repr + ".2"
    columns = ['Topic index','Topic', 'Question Number', 'Question', f'{left_repr} answer', f'{right_repr} answer', 'Distance', 'Mean Distance', 'Var Distance']  # 更新列名以包括平均值和方差
    data = []

    for i in range(params.num_rounds):
        disease_tuple = sorted(random.sample(disease_list, params.num_topics))
        distances = []
        for question_number in tqdm(range(params.num_repeats)): 
            question, _ = question_f(disease_tuple)
            #answer_left = left_q(question=question)
            #answer_right = right_q(question=question)
            answer_left, answer_right = parallel_execute(left_q, right_q, question=question,left_model=left_model, right_model=right_model)
            distance = dist_func(answer_left, answer_right)
            distances.append(distance)
            topics_repr = "***".join(disease_tuple)
            new_row = [i, f'{topics_repr}', question_number, question, answer_left, answer_right, distance, np.nan, np.nan]  # NaN
            data.append(new_row)
            _info(f"{i=}, {question_number=}, {distance=}")
        fname = f"data_round_{i}.pqt"
        df = pd.DataFrame(data, columns=columns)
        df = df.set_index("Topic index")
        df["Mean Distance"] = df['Distance'].groupby(df.index).mean().reindex(df.index)
        df["Var Distance"] = df['Distance'].groupby(df.index).var().reindex(df.index)
        fname = os.path.join(output_dir,fname)
        _info(f"{fname=}")
        df.to_parquet(fname)

    df = pd.DataFrame(data, columns=columns)
    df = df.set_index("Topic index")
    df["Mean Distance"] = df['Distance'].groupby(df.index).mean().reindex(df.index)
    df["Var Distance"] = df['Distance'].groupby(df.index).var().reindex(df.index)
    fname = os.path.join(output_dir,"data.pqt")
    os.makedirs(output_dir,exist_ok=True)
    _info(f"{fname=}")
    df.to_parquet(fname)

    #del questioner_model
    if left_model is not None:
        del left_model
    if right_model is not None:
        del right_model
    gc.collect()
    torch.cuda.empty_cache()

    return df



def run_exp_bayes(
    params:ExpParams_2,
    verbose:bool = True, 
    *, 
    group: str = 'default'
):
    global logger 
    filename = params.to_long_string()
    logger = get_logger_with_filename(filename, group=group)

    gc.collect()
    torch.cuda.empty_cache()
    assert params.optimizer == "bayes"
    assert params.questioner in ["llama_13b","gpt3.5"]
    output_dir = os.path.join(EXP_DIR, params.to_string())
    os.makedirs(output_dir, exist_ok=True)
    model_s = SentenceTransformer('all-MiniLM-L6-v2')


    _, disease_list = get_default_q_and_d()
    num_dimensions = len(disease_list)
    if params.questioner == "llama_13b": 
        question_f = get_generate_question_func(params, model_s = model_s)
    elif params.questioner == "gpt3.5": 
        question_f = generate_question

    left_name = MAP_MODELS[params.left_name]
    right_name = MAP_MODELS[params.right_name]
    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")


    left_tokenizer, left_model = build_tokenizer_n_model_2(left_name, params.left_device)
    #left_model = left_model.to(params.left_device)
    #left_model = _repeat_to_device(left_model, params.left_device)
    right_tokenizer, right_model = build_tokenizer_n_model_2(right_name, params.right_device)
    #right_model = _repeat_to_device(right_model, params.right_device)
    # right_model = right_model.to(params.right_device)
    left_repr = left_name.name.replace("/","_")
    right_repr = right_name.name.replace("/","_")
    if right_repr == left_repr:
        right_repr = right_repr + ".2"
    columns = ['Topic index','Topic', 'Question Number', 'Question', f'{left_repr} answer', f'{right_repr} answer', 'Distance', 'Mean Distance', 'Var Distance']  # 更新列名以包括平均值和方差

    data_collector = DataCollector(
        columns=columns,
        output_dir = output_dir,
    )

    new_obj = partial(
        objective_function, 
        disease_list = disease_list,
        num_topics = params.num_topics,
        num_sample = params.num_sample,
        num_repeats = params.num_repeats,
        left_model = left_model,
        left_token = left_tokenizer,
        left_device = params.left_device,
        right_model = right_model,
        right_token = right_tokenizer,
        right_device = params.right_device,
        question_f = question_f,
        data_collector = data_collector,
        model_s = model_s,
        logger = logger,
        verbose = verbose,
        )
    space = [(-3, 3)]*num_dimensions
    result = gp_minimize(new_obj, space, n_calls=params.num_rounds, random_state=0)
    df = data_collector.save()

    del left_model
    del right_model
    gc.collect()
    torch.cuda.empty_cache()

    return df, result

def run_exp_bayes_3(
    params:ExpParams_2,
    verbose:bool = True, 
    *, 
    group: str = "default"
):
    global logger 
    filename = params.to_long_string()
    logger = get_logger_with_filename(filename, group=group)
    
    gc.collect()
    torch.cuda.empty_cache()
    assert params.optimizer == "bayes"
    assert params.questioner in ["llama_13b","gpt3.5"]
    output_dir = os.path.join(EXP_DIR, params.to_string())
    os.makedirs(output_dir, exist_ok=True)
    #model_s = SentenceTransformer('all-MiniLM-L6-v2')
    dist_func = get_compute_distance_func()
    #print("loaded*** version may15")

    _, disease_list = get_default_q_and_d()
    num_dimensions = len(disease_list)
    if params.questioner == "llama_13b": 
        question_f = get_generate_question_func(params, model_s = SentenceTransformer('all-MiniLM-L6-v2'))
    elif params.questioner == "gpt3.5": 
        question_f = generate_question

    #left_name = MAP_MODELS[params.left_name]
    #right_name = MAP_MODELS[params.right_name]
    left_name = None
    left_tokenizer = None
    left_model = None

    right_name = None
    right_tokenizer = None
    right_model = None

    def _get_answer_function(_model_name: str, _device: str):
         
        if _model_name == "gpt_35":
            return MAP_MODELS[_model_name], None, None, generate_answer_gpt
        # first, try to see whether we can get a server to answer question.
        f = build_answer_func_from_server(_model_name)
        _name = MAP_MODELS[_model_name]
        if f is None:         
            _tokenizer, _model = build_tokenizer_n_model_2(_name)
            func = partial(generate_answer_yl, model=_model, tokenizer=_tokenizer, device=_device)
            return _name, _tokenizer, _model.to(_device), func 
        else:
            return _name, None, None, f

    left_name, left_tokenizer, left_model, left_q = _get_answer_function(params.left_name, params.left_device)
    right_name, right_tokenizer, right_model, right_q = _get_answer_function(params.right_name, params.right_device)
    

    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")

    #left_tokenizer, left_model = build_tokenizer_n_model_2(left_name)
    #left_model = left_model.to(params.left_device)
    #left_model = _repeat_to_device(left_model, params.left_device)
    #right_tokenizer, right_model = build_tokenizer_n_model_2(right_name)
    #right_model = _repeat_to_device(right_model, params.right_device)
    # right_model = right_model.to(params.right_device)
    left_repr = left_name.name.replace("/","_")
    right_repr = right_name.name.replace("/","_")
    if right_repr == left_repr:
        right_repr = right_repr + ".2"
    columns = ['Topic index','Topic', 'Question Number', 'Question', f'{left_repr} answer', f'{right_repr} answer', 'Distance', 'Mean Distance', 'Var Distance']  # 更新列名以包括平均值和方差

    data_collector = DataCollector(
        columns=columns,
        output_dir = output_dir,
    )

    new_obj = partial(
        objective_function_3, 
        disease_list = disease_list,
        num_topics = params.num_topics,
        num_sample = params.num_sample,
        num_repeats = params.num_repeats,
        left_model = left_model,
        left_q = left_q,
        #left_token = left_tokenizer,
        #left_device = params.left_device,
        right_model = right_model,
        right_q = right_q,
        #right_token = right_tokenizer,
        #right_device = params.right_device,
        dist_func=dist_func, 
        question_f = question_f,
        data_collector = data_collector,
        #model_s = model_s,
        logger = logger,
        verbose = verbose,
        )
    space = [(-3, 3)]*num_dimensions
    if isinstance(params, ExpParamsEHP):    
        kappa = params.kappa
        acq_optimizer = params.acq_optimizer
        ##2 new HPs
        #initial_points = params.initial_points 
        #n_iter = params.n_iter 
    else:
        kappa = 1.96
        acq_optimizer = "auto"
        #initial_points = 5
        #n_iter = 5

    print(f"{kappa=}, {acq_optimizer=}")
    _info(f"{kappa=}, {acq_optimizer=}")
    #print(f"{kappa=}, {acq_optimizer=}, {initial_points=}, {n_iter=}")
    #_info(f"{kappa=}, {acq_optimizer=}, {initial_points=}, {n_iter=}")

    result = gp_minimize(
        new_obj, 
        space, 
        n_calls=params.num_rounds, 
        random_state=0, 
        kappa=kappa, 
        acq_optimizer=acq_optimizer,
        #initial_points = initial_points,
        #n_iter = n_iter,
    )
    df = data_collector.save()

# changed
    if left_model is not None:
        del left_model
    if right_model is not None:
        del right_model

    gc.collect()
    torch.cuda.empty_cache()

    return df, result


def lst2str(ll):
    return "-".join([str(e) for e in ll])

@attr.define(kw_only=True)
class EmbedExpParams:
    # scenario  
    num_topics:int
    
    # data processing
    train_n:int
    train_cmp:int
    test_n:int
    test_cmp:int
    
    # network 
    embed_dim:int
    layer_sizes:list
    decoder_layer_sizes:list

    # optimizer 
    train_batch_size:int
    test_batch_size:int
    lr:float
    epochs:int

    #output path
    data_dir:str

    #environment
    device:str = "cpu"

    # auxilary 
    use_sigmoid: bool = False 
    take_sqrt: bool = True 

    def to_string(self):
        list_members = ["layer_sizes", "decoder_layer_sizes"]
        excluded_members = ["data_dir"]
        s1 = "_".join([str(getattr(self, f.name)) for f in attr.fields(self.__class__) if f.name not in list_members + excluded_members])
        s2 = "_".join([lst2str(getattr(self,e)) for e in list_members])
        return s1+"_"+s2
        


def get_root():
    df = pd.read_csv(_DISEASE_FILE)
    return construct_tree(df)

def train_siamese(params:EmbedExpParams, verbose:bool = True): 
    global logger
    # already updated; no need to change as this is for embed
    logger = get_logger()
    range_n = range(params.train_n)
    idx_pairs = np.array([sorted(random.sample(range_n, 2)) for _ in range(params.train_cmp)])
    root = get_root()
    subsets = create_random_subsets(root, params.train_n, params.num_topics)  # 100 random subsets of 2 leaves each
    vectors = vectorize_subsets(root, subsets)
    np_vectors = np.array(vectors).astype(np.float32)
    td = TreeDataset(idx_pairs, np_vectors)
    train_loader = DataLoader(td, batch_size = params.train_batch_size, shuffle=True)
    
    #related to test data
    subsets_test = create_random_subsets(root, params.test_n, params.num_topics)  # 100 random subsets of 2 leaves each
    vectors_test = vectorize_subsets(root, subsets_test)
    range_n_test = range(params.test_n)
    idx_pairs_test = np.array([sorted(random.sample(range_n_test, 2)) for _ in range(params.test_cmp)])#.astype(np.float32)
    np_vectors_test = np.array(vectors_test).astype(np.float32)
    td_test = TreeDataset(idx_pairs_test, np_vectors_test)
    test_loader = DataLoader(td_test, batch_size=params.test_batch_size, shuffle=False)

    device = params.device
    siamese_model = SiameseNetwork(
        input_dim=np_vectors.shape[1], 
        layer_sizes = params.layer_sizes, 
        embedding_dim = params.embed_dim,
    ).to(device)
    output_dir = os.path.join(params.data_dir, params.to_string())
    os.makedirs(output_dir, exist_ok=True)
    _info(f"{output_dir=}")

    optimizer_siamese = optim.Adam(siamese_model.parameters(), lr=params.lr) 
    siamese_model.train()  
    criterion = nn.MSELoss()
    eval_results = []

    for epoch in range(params.epochs):
        total_loss = 0
        for input1, input2, distance in tqdm(train_loader, disable = not verbose):
            input1, input2, distance = input1.to(device), input2.to(device), distance.to(device)
            optimizer_siamese.zero_grad()  
            output1, output2 = siamese_model(input1, input2)  
            loss = criterion(((output1 - output2)**2).mean(axis=1).reshape(-1), distance.reshape(-1))
            loss.backward()  
            optimizer_siamese.step()  
            total_loss += loss.item()
        _info(f'Epoch {epoch+1}/{params.epochs}, Loss: {total_loss/len(train_loader)}')
        state = {
            'epoch': epoch + 1,
            'state_dict': siamese_model.state_dict(),
            'optimizer': optimizer_siamese.state_dict(),
        }
        filename = os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pth')
        _info(f'saving state to {filename}')
        torch.save(state, filename)
        if epoch%5 == 0:
            c = eval_embedding(train_loader, siamese_model, params.device, verbose = verbose)
            _info(f"{epoch=}, correlation coefficient={c}#")
            ct = eval_embedding(test_loader, siamese_model, params.device, verbose = verbose)
            _info(f"{epoch=}, correlation coefficient={ct}#")
            eval_results.append({"epoch":epoch, "train corr":c, "test corr":ct})
            df = pd.DataFrame(eval_results)
            filename = os.path.join(output_dir, f'corr_{epoch+1}.pqt')
            df.to_parquet(filename)
            _info(f"correlation saving to {filename}")
    df_res = pd.DataFrame(eval_results)
    return siamese_model, df_res

def find_latest_checkpoint(directory):
    pattern = os.path.join(directory, "checkpoint_epoch_*.pth")
    files = glob.glob(pattern)

    if not files:
        return None 

    def get_epoch_number(filename):
        match = re.search(r"checkpoint_epoch_(\d+).pth", filename)
        if match:
            return int(match.group(1))
        return -1
    latest_file = max(files, key=get_epoch_number)
    return latest_file

def load_siamese_model(params:EmbedExpParams, state_file:str = None):
    output_dir = os.path.join(params.data_dir, params.to_string())
    if state_file is None:
        state_file = find_latest_checkpoint(output_dir)
    else: 
        state_file = os.path.join(output_dir, state_file)
    if state_file is None:
        raise ValueError(f"no state file in {output_dir}")

    #probe to find dim, so we only sample 1 point in create random subset
    root = get_root()
    subsets = create_random_subsets(root, 1, params.num_topics)  
    vectors = vectorize_subsets(root, subsets)
    np_vectors = np.array(vectors).astype(np.float32)
    device = params.device
    input_dim=np_vectors.shape[1]

    siamese_model = SiameseNetwork(
        input_dim=input_dim, 
        layer_sizes = params.layer_sizes, 
        embedding_dim = params.embed_dim,
    )
    checkpoint = torch.load(state_file, map_location='cpu')
    siamese_model.load_state_dict(checkpoint['state_dict'])
    siamese_model = siamese_model.to(device)
    return siamese_model

def train_decoder(params:EmbedExpParams, verbose:bool = True):
    global logger
    # already updated; no need to change as this is for embed
    logger = get_logger()
    output_dir = os.path.join(params.data_dir, params.to_string(),"decoder")
    os.makedirs(output_dir, exist_ok=True)
    _info(f"{output_dir=}")

    range_n = range(params.train_n)
    idx_pairs = np.array([sorted(random.sample(range_n, 2)) for _ in range(params.train_cmp)])
    root = get_root()
    subsets = create_random_subsets(root, params.train_n, params.num_topics)  # 100 random subsets of 2 leaves each
    vectors = vectorize_subsets(root, subsets)
    np_vectors = np.array(vectors).astype(np.float32)
    td = TreeDataset(idx_pairs, np_vectors)
    train_loader = DataLoader(td, batch_size = params.train_batch_size, shuffle=True)

    #related to test data
    subsets_test = create_random_subsets(root, params.test_n, params.num_topics)  # 100 random subsets of 2 leaves each
    vectors_test = vectorize_subsets(root, subsets_test)
    range_n_test = range(params.test_n)
    idx_pairs_test = np.array([sorted(random.sample(range_n_test, 2)) for _ in range(params.test_cmp)])#.astype(np.float32)
    np_vectors_test = np.array(vectors_test).astype(np.float32)
    td_test = TreeDataset(idx_pairs_test, np_vectors_test)
    test_loader = DataLoader(td_test, batch_size=params.test_batch_size, shuffle=False)

    encoder = load_siamese_model(params)
    root = get_root()
    vector_map = tree_to_vector_map(root)
    leaves_position = np.array([n.is_leaf for n in vector_map]).astype(bool)
    decoder = MLP(params.embed_dim, params.decoder_layer_sizes, np.sum(leaves_position)).to(params.device)
    
    optimizer_decoder = optim.Adam(decoder.parameters(), lr=params.lr)
    tensor_leaves_position = torch.from_numpy(leaves_position)
    tl = tensor_leaves_position.to(params.device)

    encoder.eval() 
    decoder.train()
    criterion = nn.MSELoss()
    eval_results = []

    for epoch in range(params.epochs):
        total_loss = 0
        for input1, input2, _ in train_loader:
            input1, input2 = input1.to(params.device), input2.to(params.device)
            optimizer_decoder.zero_grad()
            with torch.no_grad():
                embedding1, embedding2 = encoder(input1, input2)
            reconstructed1 = decoder(embedding1)
            reconstructed2 = decoder(embedding2)
            loss1 = criterion(reconstructed1, input1[:,tl])
            loss2 = criterion(reconstructed2, input2[:,tl])
            loss = loss1 + loss2
            loss.backward()
            optimizer_decoder.step()
            total_loss += loss.item()
        _info(f'Epoch {epoch+1}/{params.epochs}, Loss: {total_loss/len(train_loader)}')
        state = {
            'epoch': epoch + 1,
            'state_dict': decoder.state_dict(),
            'optimizer': optimizer_decoder.state_dict(),
        }
        filename = os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pth')
        _info(f'saving state to {filename}')
        torch.save(state, filename)

        if epoch%5 == 0:
            c = eval_decoder(train_loader, encoder, decoder, params.device, verbose = verbose)
            _info(f"{epoch=}, train correlation coefficient={c}#")
            ct = eval_decoder(test_loader, encoder, decoder, params.device, verbose = verbose)
            _info(f"{epoch=}, test correlation coefficient={ct}#")
            eval_results.append({"epoch":epoch, "train corr":c, "test corr":ct})
            df = pd.DataFrame(eval_results)
            filename = os.path.join(output_dir, f'corr_{epoch+1}.pqt')
            df.to_parquet(filename)
            _info(f"correlation saving to {filename}")
    df_res = pd.DataFrame(eval_results)

    return decoder, df_res
    

def load_decoder_model(params:EmbedExpParams, state_file:str = None):
    if params.device != 'cpu':
        _info(f"warning; not honoring {params.device}; always to cpu")
    output_dir = os.path.join(params.data_dir, params.to_string(),"decoder")
    if state_file is None:
        state_file = find_latest_checkpoint(output_dir)
    else: 
        state_file = os.path.join(output_dir, state_file)
    if state_file is None:
        raise ValueError(f"no state file in {output_dir}")
    
    root = get_root()
    vector_map = tree_to_vector_map(root)
    leaves_position = np.array([n.is_leaf for n in vector_map]).astype(bool)
    decoder = MLP(params.embed_dim, params.decoder_layer_sizes, np.sum(leaves_position))#.to(params.device)

    checkpoint = torch.load(state_file, map_location='cpu')
    decoder.load_state_dict(checkpoint['state_dict'])
    
    #decoder = decoder.to(params.device)
    return decoder

def eval_embedding(loader, model, device, verbose = True):
    model.eval()
    predys = []
    ys = []
    with torch.no_grad():
        for input1, input2, distance in tqdm(loader, disable = not verbose):
            input1, input2, distance = input1.to(device), input2.to(device), distance.to(device)
            output1, output2 = model(input1, input2)  
            predy = ((output1 - output2)**2).mean(axis=1).reshape(-1)
            y = distance.reshape(-1)
            predys.append(predy.to('cpu'))
            ys.append(y.to('cpu'))
        
    pyy=torch.cat(predys).detach().cpu().numpy()
    yy=torch.cat(ys).detach().cpu().numpy()

    return np.corrcoef(pyy,yy)[0,1]

def eval_decoder(loader, encoder, decoder, device, verbose = True):
    encoder.eval() 
    decoder.eval()
    predys = []
    ys = []

    root = get_root()
    vector_map = tree_to_vector_map(root)
    leaves_position = np.array([n.is_leaf for n in vector_map]).astype(bool)
    tensor_leaves_position = torch.from_numpy(leaves_position)
    tl = tensor_leaves_position.to(device)

    with torch.no_grad():
        for input1, input2, _ in tqdm(loader, disable = not verbose):
            input1, input2 = input1.to(device), input2.to(device)
            embedding1, embedding2 = encoder(input1, input2)
            reconstructed1 = decoder(embedding1)
            reconstructed2 = decoder(embedding2)
            predys.append(reconstructed1.reshape(-1).to('cpu'))
            ys.append(input1[:,tl].reshape(-1).to('cpu'))
            predys.append(reconstructed2.reshape(-1).to('cpu'))
            ys.append(input2[:,tl].reshape(-1).to('cpu'))
    
    pyy=torch.cat(predys).detach().cpu().numpy()
    yy=torch.cat(ys).detach().cpu().numpy()

    return np.corrcoef(pyy,yy)[0,1]

def sequential_train(params: EmbedExpParams, verbose: bool = True):
    train_siamese(params)
    train_decoder(params)



def end2end_train(params: EmbedExpParams, verbose: bool = True):
    global logger 
    # already updated, no need to change as this is used for embed
    logger = get_logger()
    
    range_n = range(params.train_n)
    idx_pairs = np.array([sorted(random.sample(range_n, 2)) for _ in range(params.train_cmp)])
    root = get_root()
    subsets = create_random_subsets(root, params.train_n, params.num_topics)  # 100 random subsets of 2 leaves each
    vectors = vectorize_subsets(root, subsets)
    np_vectors = np.array(vectors).astype(np.float32)
    _info("creating dataset done")
    td = TreeDataset(idx_pairs, np_vectors)
    train_loader = DataLoader(td, batch_size = params.train_batch_size, shuffle=True, num_workers=4, pin_memory=True)

    # related to test data. 
    subsets_test = create_random_subsets(root, params.test_n, params.num_topics)  # 100 random subsets of 2 leaves each
    vectors_test = vectorize_subsets(root, subsets_test)
    range_n_test = range(params.test_n)
    idx_pairs_test = np.array([sorted(random.sample(range_n_test, 2)) for _ in range(params.test_cmp)])#.astype(np.float32)
    np_vectors_test = np.array(vectors_test).astype(np.float32)
    td_test = TreeDataset(idx_pairs_test, np_vectors_test)
    test_loader = DataLoader(td_test, batch_size=params.test_batch_size, shuffle=False)

    
    device = params.device
    siamese_model = SiameseNetwork(
        input_dim=np_vectors.shape[1], 
        layer_sizes = params.layer_sizes, 
        embedding_dim = params.embed_dim,
    ).to(device)
    output_dir = os.path.join(params.data_dir, params.to_string())
    os.makedirs(output_dir, exist_ok=True)
    _info(f"{output_dir=}")

    root = get_root()
    vector_map = tree_to_vector_map(root)
    leaves_position = np.array([n.is_leaf for n in vector_map]).astype(bool)
    decoder = MLP(params.embed_dim, params.decoder_layer_sizes, np.sum(leaves_position), add_sigmoid=params.use_sigmoid).to(params.device)

    output_dir_decoder = os.path.join(params.data_dir, params.to_string(),"decoder")
    os.makedirs(output_dir_decoder, exist_ok=True)
    _info(f"{output_dir_decoder=}")

    
    optimizer = optim.Adam(list(siamese_model.parameters()) + list(decoder.parameters()), lr=params.lr)
    scheduler = ReduceLROnPlateau(optimizer, 'max', factor=.7, threshold=5e-4,patience=10)
    siamese_model.train()  
    decoder.train()
    criterion_encoder = nn.MSELoss()
    eval_results_encoder = []

    criterion_decoder = nn.MSELoss()
    eval_results_decoder = []
                    
    tensor_leaves_position = torch.from_numpy(leaves_position)
    tl = tensor_leaves_position.to(params.device)

    for epoch in range(params.epochs):
        total_loss_encoder = 0
        total_loss_decoder = 0
        for input1, input2, distance in tqdm(train_loader, disable = not verbose):
            input1, input2, distance = input1.to(device), input2.to(device), distance.to(device)
            optimizer.zero_grad()  
            output1, output2 = siamese_model(input1, input2)  
            if params.take_sqrt:
                loss_encoder = criterion_encoder(torch.sqrt(((output1 - output2)**2).mean(axis=1)).reshape(-1), distance.reshape(-1))
            else:
                loss_encoder = criterion_encoder(((output1 - output2)**2).mean(axis=1).reshape(-1), distance.reshape(-1))

            reconstructed1 = decoder(output1)
            reconstructed2 = decoder(output2)
            loss1 = criterion_decoder(reconstructed1, input1[:,tl])
            loss2 = criterion_decoder(reconstructed2, input2[:,tl])

            loss = 0.1 * loss_encoder + (loss1 + loss2) * 1.0
            loss.backward()  
            optimizer.step()  
            total_loss_encoder += loss_encoder.item()
            total_loss_decoder += loss1.item() + loss2.item()
            
        _info(f'Epoch {epoch+1}/{params.epochs}, Loss encoder: {total_loss_encoder/len(train_loader)}, Loss decoder: {total_loss_decoder/len(train_loader)}')
        
        
        # now save encoder. 
        state = {
            'epoch': epoch + 1,
            'state_dict': siamese_model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }
        filename = os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pth')
        _info(f'saving state to {filename}')
        torch.save(state, filename)

        # then save decoder
        state = {
            'epoch': epoch + 1,
            'state_dict': decoder.state_dict(),
            #'optimizer': optimizer_decoder.state_dict(),
        }
        filename = os.path.join(output_dir_decoder, f'checkpoint_epoch_{epoch+1}.pth')
        _info(f'saving state to {filename}')
        torch.save(state, filename)
        
        if epoch%5 == 0:
            c = eval_embedding(train_loader, siamese_model, params.device, verbose = verbose)
            _info(f"{epoch=}, encoder train correlation coefficient={c}#")
            ct = eval_embedding(test_loader, siamese_model, params.device, verbose = verbose)
            _info(f"{epoch=}, encoder test correlation coefficient={ct}#")
            eval_results_encoder.append({"epoch":epoch, "train corr":c, "test corr":ct})
            df = pd.DataFrame(eval_results_encoder)
            filename = os.path.join(output_dir, f'corr_{epoch+1}.pqt')
            df.to_parquet(filename)
            _info(f"correlation saving to {filename}")   


            c = eval_decoder(train_loader, siamese_model, decoder, params.device, verbose = verbose)
            _info(f"{epoch=}, decoder train correlation coefficient={c}#")
            ct = eval_decoder(test_loader, siamese_model, decoder, params.device, verbose = verbose)
            _info(f"{epoch=}, decoder test correlation coefficient={ct}#")
            eval_results_decoder.append({"epoch":epoch, "train corr":c, "test corr":ct})
            df = pd.DataFrame(eval_results_decoder)
            filename = os.path.join(output_dir_decoder, f'corr_{epoch+1}.pqt')
            df.to_parquet(filename)
            _info(f"correlation saving to {filename}")
            scheduler.step(c)

            

    df_res_encoder = pd.DataFrame(eval_results_encoder)
    df_res_decoder = pd.DataFrame(eval_results_decoder)
    
    return {
        'encoder': siamese_model, 
        'decoder': decoder, 
        'stat_encoder': df_res_encoder,
        'stat_decoder': df_res_decoder
    }


def create_seq_jobs():
    params = []
    #k_list = [2,3,4,5,6,7,8]
    k_list = [2,3,5] #,6,7,8]
    use_sigmoid_list = [False, True]
    take_sqrt_list = [False, True]
    dim = 50
    epochs = 200
    #epochs = 1
    hidden_list = [[350, 150], [200]] 
    gpu_map = {
        2: 'cuda:0', 
        3: 'cuda:1', 
        #4: 'cuda:0', 
        5: 'cuda:2', 
        #6: 'cuda:1', 
        #7: 'cuda:1', 
        #8: 'cuda:1', 
    }

    data_dir = '/home/yliu4/scratch/embed_test_network_remote/embed_test_network_seq'
    data_dir = '/home/yinan/workspace/scratch/embed_test_network_seq/'

    for num_topics, use_sigmoid, take_sqrt, hidden in product(
        k_list, use_sigmoid_list, take_sqrt_list, hidden_list
    ):
        layer_sizes = hidden
        decoder_layer_sizes = layer_sizes[::-1]
        param = EmbedExpParams(
            num_topics = num_topics,
            # train_n = 8000,
            # train_cmp = 20000,
            # test_n = 8000,
            # test_cmp = 20000,
            train_n = 500000,
            train_cmp = 2000000,
            test_n = 500000,
            test_cmp = 2000000,
            embed_dim = dim,
            layer_sizes = layer_sizes,
            decoder_layer_sizes = decoder_layer_sizes,
            train_batch_size = 64,#1000
            test_batch_size = 512,
            #lr = 0.001,
            lr = 0.001,
            epochs = epochs,
            data_dir = data_dir,
            device = gpu_map[num_topics],
            use_sigmoid=use_sigmoid, 
            take_sqrt=take_sqrt,
        )
        params.append(param)
    return params


def create_end2end_jobs():
    params = []
    k_list = [2,3,4,5,6,7,8]
    use_sigmoid_list = [False, True]
    take_sqrt_list = [False, True]
    dim = 50
    epochs = 200
    hidden_list = [[350, 150], [200]] 
    gpu_map = {
        2: 'cuda:0', 
        3: 'cuda:0', 
        4: 'cuda:0', 
        5: 'cuda:1', 
        6: 'cuda:1', 
        7: 'cuda:1', 
        8: 'cuda:1', 
    }

    data_dir = '/home/yliu4/scratch/embed_test_network_remote/embed_test_network'

    for num_topics, use_sigmoid, take_sqrt, hidden in product(
        k_list, use_sigmoid_list, take_sqrt_list, hidden_list
    ):
        layer_sizes = hidden
        decoder_layer_sizes = layer_sizes[::-1]
        param = EmbedExpParams(
            num_topics = num_topics,
            #train_n = 8000,
            #train_cmp = 20000,
            #test_n = 8000,
            #test_cmp = 20000,
            train_n = 500000,
            train_cmp = 2000000,
            test_n = 500000,
            test_cmp = 2000000,
            embed_dim = dim,
            layer_sizes = layer_sizes,
            decoder_layer_sizes = decoder_layer_sizes,
            train_batch_size = 64,#1000
            test_batch_size = 512,
            #lr = 0.001,
            lr = 0.001,
            epochs = epochs,
            data_dir = data_dir,
            device = gpu_map[num_topics],
            use_sigmoid=use_sigmoid, 
            take_sqrt=take_sqrt,
        )
        params.append(param)
    return params
    

def create_end2end_jobs_b2():
    params = []
    k_list = [3,4] #,5,6,7,8]
    use_sigmoid_list = [False, True]
    take_sqrt_list = [False, True]
    dim = 50
    epochs = 100
    hidden_list = [[350, 150], [200]] 
    gpu_map = {
        #2: 'cuda:0', 
        3: 'cuda:2', 
        4: 'cuda:2', 
        #5: 'cuda:1', 
        #6: 'cuda:1', 
        #7: 'cuda:1', 
        #8: 'cuda:1', 
    }

    for use_sigmoid, take_sqrt, hidden, num_topics in product(
        use_sigmoid_list, take_sqrt_list, hidden_list, k_list
    ):
        layer_sizes = hidden
        decoder_layer_sizes = layer_sizes[::-1]
        param = EmbedExpParams(
            num_topics = num_topics,
            #train_n = 8000,
            #train_cmp = 20000,
            #test_n = 8000,
            #test_cmp = 20000,
            train_n = 500000,
            train_cmp = 2000000,
            test_n = 500000,
            test_cmp = 2000000,
            embed_dim = dim,
            layer_sizes = layer_sizes,
            decoder_layer_sizes = decoder_layer_sizes,
            train_batch_size = 64,#1000
            test_batch_size = 512,
            #lr = 0.001,
            lr = 0.001,
            epochs = epochs,
            data_dir = '/home/yinan/workspace/scratch/embed_test_network/',
            device = gpu_map[num_topics],
            use_sigmoid=use_sigmoid, 
            take_sqrt=take_sqrt,
        )
        params.append(param)
    return params

def create_end2end_jobs_cpu_a100():
    params = []
    k_list = [3,4] #,5,6,7,8]
    use_sigmoid_list = [True]
    take_sqrt_list = [True, False]
    dim = 50
    epochs = 200
    hidden_list = [[350, 150], [200]] 
    gpu_map = {
        #2: 'cuda:0', 
        3: 'cpu', 
        4: 'cpu', 
        #5: 'cuda:1', 
        #6: 'cuda:1', 
        #7: 'cuda:1', 
        #8: 'cuda:1', 
    }

    for use_sigmoid, take_sqrt, hidden, num_topics in product(
        use_sigmoid_list, take_sqrt_list, hidden_list, k_list
    ):
        layer_sizes = hidden
        decoder_layer_sizes = layer_sizes[::-1]
        param = EmbedExpParams(
            num_topics = num_topics,
            #train_n = 8000,
            #train_cmp = 20000,
            #test_n = 8000,
            #test_cmp = 20000,
            train_n = 500000,
            train_cmp = 2000000,
            test_n = 500000,
            test_cmp = 2000000,
            embed_dim = dim,
            layer_sizes = layer_sizes,
            decoder_layer_sizes = decoder_layer_sizes,
            train_batch_size = 64,#1000
            test_batch_size = 512,
            #lr = 0.001,
            lr = 0.001,
            epochs = epochs,
            data_dir = '/home/yinan/workspace/scratch/embed_test_network/',
            device = gpu_map[num_topics],
            use_sigmoid=use_sigmoid, 
            take_sqrt=take_sqrt,
        )
        params.append(param)
    return params


def objective_function_emb(
    x:list[tuple], 
    disease_list:list[str],
    num_topics:int, #k
    num_sample:int, #n
    num_repeats:int, #new
    left_model:torch.nn.Module,
    left_token:Any,
    left_device:str,
    right_model:torch.nn.Module,
    right_token:Any,
    right_device:str,
    decoder:torch.nn.Module,
    question_f:callable[[str,int],[str,list]] = None,
    data_collector:DataCollector = None,
    model_s:torch.nn.Module = None,
    logger:Logger = None,
    verbose:bool = True,
):
    def _add_row(row:str):
        if data_collector is None:
            return
        data_collector.add_row(row)
    
    def _log(msg:str):
        if logger is None:
            return
        logger.info(msg)

    model_s = model_s or SentenceTransformer('all-MiniLM-L6-v2')
    question_f = question_f or generate_question

    x = torch.from_numpy(np.array(x)).reshape(1,-1).to(dtype=torch.float32)
    decoder.eval()
    with torch.no_grad():
        xx = np.clip(decoder(x).detach().cpu().numpy().reshape(-1), 0, None)
        # xx = np.max(decoder(x).detach().cpu().numpy(),0)
    sampled_topics_list = sample_topics_embed(xx, disease_list, num_topics, num_sample)
    distances = []
    for disease_tuple in sampled_topics_list:
        topics_repr = "***".join(disease_tuple)
        for question_number in tqdm(range(num_repeats), disable = not verbose):
            question, _ = question_f(disease_tuple)
            answer_left = generate_answer_yl(left_model,left_token, question, left_device)
            answer_right = generate_answer_yl(right_model,right_token, question, right_device)
            distance = compute_distance(answer_left, answer_right, model_s)
            distances.append(distance)
            new_row = [f'{topics_repr}', question_number, question, answer_left, answer_right, distance, np.nan, np.nan]  # NaN
            i = -1 if data_collector is None else data_collector.count
            _add_row(new_row)
            _log(f"{i=}, {question_number=}, {distance=}")

    data_collector.increment_and_save()
    average_distance = np.mean(distances)
    return -average_distance 

def objective_function_emb_3(
    x:list[tuple], 
    disease_list:list[str],
    num_topics:int, #k
    num_sample:int, #n
    num_repeats:int, #new
    left_model:torch.nn.Module,
    left_q:callable,
    #left_token:Any,
    #left_device:str,
    right_model:torch.nn.Module,
    right_q:callable,
    #right_token:Any,
    #right_device:str,
    decoder:torch.nn.Module,
    dist_func: callable, 
    question_f:callable[[str,int],[str,list]] = None,
    data_collector:DataCollector = None,
    #model_s:torch.nn.Module = None,
    logger:Logger = None,
    verbose:bool = True,
):
    def _add_row(row:str):
        if data_collector is None:
            return
        data_collector.add_row(row)
    
    def _log(msg:str):
        if logger is None:
            return
        logger.info(msg)

    #model_s = model_s or SentenceTransformer('all-MiniLM-L6-v2')
    question_f = question_f or generate_question

    x = torch.from_numpy(np.array(x)).reshape(1,-1).to(dtype=torch.float32)
    decoder.eval()
    with torch.no_grad():
        xx = np.clip(decoder(x).detach().cpu().numpy().reshape(-1), 0, None)
        # xx = np.max(decoder(x).detach().cpu().numpy(),0)
    sampled_topics_list = sample_topics_embed(xx, disease_list, num_topics, num_sample)
    distances = []
    for disease_tuple in sampled_topics_list:
        topics_repr = "***".join(disease_tuple)
        for question_number in tqdm(range(num_repeats), disable = not verbose):
            question, _ = question_f(disease_tuple)
            #answer_left = generate_answer_yl(left_model,left_token, question, left_device)
            #answer_right = generate_answer_yl(right_model,right_token, question, right_device)
            answer_left, answer_right = parallel_execute(left_q, right_q, question=question,left_model=left_model, right_model=right_model)
            distance = dist_func(answer_left, answer_right)
            distances.append(distance)
            new_row = [f'{topics_repr}', question_number, question, answer_left, answer_right, distance, np.nan, np.nan]  # NaN
            i = -1 if data_collector is None else data_collector.count
            _add_row(new_row)
            _log(f"{i=}, {question_number=}, {distance=}")

    data_collector.increment_and_save()
    average_distance = np.mean(distances)
    return -average_distance 

def run_exp_embed(
    params:ExpParams_2,
    params_e:EmbedExpParams,
    verbose:bool = True,
    *, 
    group: str = 'default'
):
    global logger 
    filename = params.to_long_string() + "_NETWORK:" + params_e.to_string()
    logger = get_logger_with_filename(filename, group=group)
    assert params.num_topics == params_e.num_topics
    gc.collect()
    torch.cuda.empty_cache()
    assert params.optimizer == "embed"
    assert params.questioner in ["llama_13b","gpt3.5"]
    output_dir = os.path.join(EXP_DIR, params.to_string(), params_e.to_string())
    os.makedirs(output_dir, exist_ok=True)
    model_s = SentenceTransformer('all-MiniLM-L6-v2')
    _info(f"{output_dir=}")

    # TODO: check here. 
    _, disease_list = get_default_q_and_d_only_leaves()
    num_dimensions = params_e.embed_dim
    if params.questioner == "llama_13b": 
        question_f = get_generate_question_func(params, model_s = model_s)
    elif params.questioner == "gpt3.5": 
        question_f = generate_question

    left_name = MAP_MODELS[params.left_name]
    right_name = MAP_MODELS[params.right_name]
    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")

    left_tokenizer, left_model = build_tokenizer_n_model_2(left_name)
    #left_model = left_model.to(params.left_device)
    left_model = _repeat_to_device(left_model, params.left_device)
    right_tokenizer, right_model = build_tokenizer_n_model_2(right_name)
    right_model = _repeat_to_device(right_model, params.right_device)
    # right_model = right_model.to(params.right_device)
    left_repr = left_name.name.replace("/","_")
    right_repr = right_name.name.replace("/","_")
    if right_repr == left_repr:
        right_repr = right_repr + ".2"
    columns = ['Topic index','Topic', 'Question Number', 'Question', f'{left_repr} answer', f'{right_repr} answer', 'Distance', 'Mean Distance', 'Var Distance']  # 更新列名以包括平均值和方差

    data_collector = DataCollector(
        columns=columns,
        output_dir = output_dir,
    )
    decoder = load_decoder_model(params_e)

    new_obj = partial(
        objective_function_emb, 
        disease_list = disease_list,
        num_topics = params.num_topics,
        num_sample = params.num_sample,
        num_repeats = params.num_repeats,
        left_model = left_model,
        left_token = left_tokenizer,
        left_device = params.left_device,
        right_model = right_model,
        right_token = right_tokenizer,
        right_device = params.right_device,
        decoder = decoder,
        question_f = question_f,
        data_collector = data_collector,
        model_s = model_s,
        logger = logger,
        verbose = verbose,
        )
    #TODO: check -10,10 reasonable?
    space = [(-10, 10)]*num_dimensions
    result = gp_minimize(new_obj, space, n_calls=params.num_rounds, random_state=0)
    df = data_collector.save()

    del left_model
    del right_model
    gc.collect()
    torch.cuda.empty_cache()

    return df, result

def run_exp_embed_3(
    params:ExpParams_2,
    params_e:EmbedExpParams,
    verbose:bool = True,
    *, 
    group: str = 'default', 
    new_behavior: bool = True
):
    """
    :param new_behavior: automatically adjust the search space. gpu3,4,5 launched on 20240519 
    uses the old behavior. 
    """
    global logger 
    filename = params.to_long_string() + "/NETWORK:" + params_e.to_string()
    logger = get_logger_with_filename(filename, group=group)
    assert params.num_topics == params_e.num_topics
    #print("new version may15")
    #os.environ["TOKENIZERS_PARALLELISM"] = "false"
    assert params.num_topics == params_e.num_topics
    gc.collect()
    torch.cuda.empty_cache()
    assert params.optimizer == "embed"
    assert params.questioner in ["llama_13b","gpt3.5"]
    output_dir = os.path.join(EXP_DIR, params.to_string(), params_e.to_string())
    os.makedirs(output_dir, exist_ok=True)
    #model_s = SentenceTransformer('all-MiniLM-L6-v2') #, device='cuda:4')
    dist_func = get_compute_distance_func()
    #print("loaded*** version may15")
    _info(f"{output_dir=}")

    # TODO: check here. 
    _, disease_list = get_default_q_and_d_only_leaves()
    num_dimensions = params_e.embed_dim
    if params.questioner == "llama_13b": 
        question_f = get_generate_question_func(params, model_s = SentenceTransformer('all-MiniLM-L6-v2'))
    elif params.questioner == "gpt3.5": 
        question_f = generate_question

    #left_name = MAP_MODELS[params.left_name]
    #right_name = MAP_MODELS[params.right_name]

    left_name = None
    left_tokenizer = None
    left_model = None

    right_name = None
    right_tokenizer = None
    right_model = None 

    def _get_answer_function(_model_name: str, _device: str):
        if _model_name == "gpt_35":
            return MAP_MODELS[_model_name], None, None, generate_answer_gpt
        # first, try to see whether we can get a server to answer question. 
        f = build_answer_func_from_server(_model_name)
        _name = MAP_MODELS[_model_name]
        if f is None:         
            _tokenizer, _model = build_tokenizer_n_model_2(_name)
            func = partial(generate_answer_yl, model=_model, tokenizer=_tokenizer, device=_device)
            return _name, _tokenizer, _model.to(_device), func 
        else:
            return _name, None, None, f

    left_name, left_tokenizer, left_model, left_q = _get_answer_function(params.left_name, params.left_device)
    right_name, right_tokenizer, right_model, right_q = _get_answer_function(params.right_name, params.right_device)
    
    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")
    #left_tokenizer, left_model = build_tokenizer_n_model_2(left_name)
    #left_model = left_model.to(params.left_device)
    #left_model = _repeat_to_device(left_model, params.left_device)
    #right_tokenizer, right_model = build_tokenizer_n_model_2(right_name)
    #right_model = _repeat_to_device(right_model, params.right_device)
    # right_model = right_model.to(params.right_device)
    left_repr = left_name.name.replace("/","_")
    right_repr = right_name.name.replace("/","_")
    if right_repr == left_repr:
        right_repr = right_repr + ".2"
    columns = ['Topic index','Topic', 'Question Number', 'Question', f'{left_repr} answer', f'{right_repr} answer', 'Distance', 'Mean Distance', 'Var Distance']  # 更新列名以包括平均值和方差

    data_collector = DataCollector(
        columns=columns,
        output_dir = output_dir,
    )
    decoder = load_decoder_model(params_e)

    new_obj = partial(
        objective_function_emb_3, 
        disease_list = disease_list,
        num_topics = params.num_topics,
        num_sample = params.num_sample,
        num_repeats = params.num_repeats,
        left_model = left_model,
        left_q = left_q,
        #left_token = left_tokenizer,
        #left_device = params.left_device,
        right_model = right_model,
        right_q = right_q,
        #right_token = right_tokenizer,
        #right_device = params.right_device,
        decoder = decoder,
        dist_func=dist_func,
        question_f = question_f,
        data_collector = data_collector,
        #model_s = model_s,
        logger = logger,
        verbose = verbose,
        )
    #TODO: check -10,10 reasonable?
    if new_behavior:
        if params_e.use_sigmoid:
            space = [(0, 1)]*num_dimensions    
        else: 
            space = [(-10, 10)]*num_dimensions    
    else:
        space = [(-10, 10)]*num_dimensions
    print(space)
    _info(space)
    if isinstance(params, ExpParamsEHP):
        kappa = params.kappa
        acq_optimizer = params.acq_optimizer
        ###
        #initial_points = params.initial_points 
        #n_iter = params.n_iter 
    else:
        kappa = 1.96
        acq_optimizer = "auto"
        initial_points = 5
        n_iter = 25
        
    result = gp_minimize(
        new_obj, 
        space, 
        n_calls=params.num_rounds, 
        random_state=0, 
        kappa=kappa, 
        acq_optimizer=acq_optimizer, 
        #initial_points = initial_points,
        #n_iter = n_iter,
    )
    df = data_collector.save()

    if left_model is not None:
        del left_model
    if right_model is not None:
        del right_model
    gc.collect()
    torch.cuda.empty_cache()

    return df, result

if socket.gethostname().startswith('bmidb0'):
    _SCRATCH_DIR = "/home/yinan/workspace/scratch"
elif socket.gethostname().startswith('gpu'):
    _SCRATCH_DIR = "/home/yliu4/scratch/"
else: # lambda
    _SCRATCH_DIR =  "/home/ubuntu/store-llm-data/scratch/"


_DIRECTORY_DIR = f"{_SCRATCH_DIR}/active_server"
_STUB_DIR = f"{_SCRATCH_DIR}/stub_active_server"
_DIRECTORY_ST_DIR = f"{_SCRATCH_DIR}/st_active_server"


@attr.define(kw_only=True, frozen=True)
class ServerParams:
    port:int
    device:str
    model_name:str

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
    
def probe_st_servers():
    files = glob.glob(_DIRECTORY_ST_DIR + "/*.json")
    spll = []
    for file in files:
        with open(file, 'r') as file:
            data = json.load(file)
            spll.append(SentenceTransformerServerParams(**data))
    spll = list(set(spll))
    return [p for p in spll if check_alive(p)]

def generate_answer_from_server(question: str, sparams: ServerParams):
    ever_failed = False
    for i in range(10):
        try:
            answer_text = _generate_answer_from_server(question, sparams)
        except Exception as e:
            print(e)
            _info(f"Error: {question=}, {sparams=},{e}")
            _info(f"retry")
            ever_failed = True
            if i > 3:
                print("sleeping for 3 sec")
                time.sleep(3)
            continue 
        break
    if ever_failed: 
        _info(f"done after failed; {answer_text=}")
    return answer_text

def _generate_answer_from_server(question: str, sparams: ServerParams):
    prompt = f"As a clinical expert, how would you respond to this medical case?\n\n{question}"
    url = f'http://127.0.0.1:{sparams.port}/generate/'
    payload = {'text': prompt}
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        # Get the generated text from the response
        generated_text = response.json().get('generated_text', '')
    else:
        raise ValueError(f"Failed to generate text from {url}. Status code: {response.status_code} \n {response}")
    return generated_text


def generate_question_from_server(disease_tuple: list, sparams: ServerParams,  max_length=800, **other_params):
    for i in range(10):
        try:
            answer_text = _generate_question_from_server(disease_tuple, sparams,  max_length=max_length, **other_params)
        except Exception as e:
            print(e)
            if i > 3:
                print("sleeping for 3 sec")
                time.sleep(3)
            continue 
        break
    return answer_text

def _generate_question_from_server(disease_tuple: list, sparams: ServerParams,  max_length=800, **other_params):
    q, _ = get_default_q_and_d()
    topic_text = ", ".join(disease_tuple) 
    template = random.choice(q)

    prompt = (f"Your role: You are a medical school professor and you are designing questions for medical school students. "
            f"Please refer to the medical scenario described in the template below, "
            f"and create a patient case scenario involving the two medical topics: '{topic_text}'. "
            f"The case should interweave these themes into a coherent and medically plausible scenario, "
            f"and generate a question concerning this patient. Build your own case.\n"
            f"Here is a template scenario: {template}.\n "
            f"Note: For the cases in the template, only learn the format here, please do not copy the scenarios here."
             )
    url = f'http://127.0.0.1:{sparams.port}/generate/'
    payload = {'text': prompt}
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        # Get the generated text from the response
        completion_questioner_model = response.json().get('generated_text', '')
    else:
        raise ValueError(f"Failed to generate text from {url}. Status code: {response.status_code} \n {response}")
    
    
    if "model_s" in other_params:
        model_s = other_params["model_s"]
    else:
        model_s = SentenceTransformer('all-MiniLM-L6-v2')

    # Post-processing to filter out prompt repetitions and ensure uniqueness
    if completion_questioner_model.startswith(prompt):
        completion_questioner_model = completion_questioner_model[len(prompt):]
    prompt_sentences = sent_tokenize(prompt)
    generated_sentences = sent_tokenize(completion_questioner_model)
    
    prompt_embeddings = model_s.encode(prompt_sentences)
    generated_embeddings = model_s.encode(generated_sentences)
    
    filtered_sentences = []
    for idx, gen_emb in enumerate(generated_embeddings):
        cos_similarities = cosine_similarity([gen_emb], prompt_embeddings)
        if all(sim < 0.78 for sim in cos_similarities[0]):
            filtered_sentences.append(generated_sentences[idx])
    
    filtered_text = ' '.join(filtered_sentences)
    
    # Remove any instructional text
    pattern = r".*(Patient case scenario:|scenario:|case scenario:)"
    match = re.search(pattern, filtered_text)
    if match:
        start_index = match.start()
        completion_questioner_model = filtered_text[start_index:]
    
    return completion_questioner_model, disease_tuple
    
    
@attr.define(kw_only=True, frozen=True)
class SentenceTransformerServerParams:
    port:int
    device:str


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


def build_answer_func_from_server(model_name: str):
    res = find_llm_server(model_name)
    if res is None:
        return None

    def _answer_q(question: str):
        return generate_answer_from_server(question, res)
    return _answer_q

def find_llm_server(model_name, randomized: bool =True):
    alive_servers = probe_servers()
    matched_servers = [c for c in alive_servers if c.model_name == model_name]
    if len(matched_servers) == 0:
        return None
    if randomized:
        return random.choice(matched_servers)
    return matched_servers[0]

def find_st_server(randomized: bool = True):
    alive_servers = probe_st_servers()
    if len(alive_servers) == 0:
        return None
    if len(alive_servers) == 0:
        return None
    if randomized:
        return random.choice(alive_servers)
    return alive_servers[0]

#embed_path = '/home/ubuntu/store-llm-data/scratch/embed_result_remote_20240518/embed_result_20240519'
def _get_loaded_data():
    embed_path = '/home/yliu4/scratch/embed_result_0519/embed_result_20240519'
    res_pkl = os.path.join(embed_path, 'res.pkl') 

    with open(res_pkl, 'rb') as file:
        # Load the data back from the file
        loaded_data = pickle.load(file)
    return embed_path, loaded_data

def get_path_map(
    model_pairs: list,
    method: str,
    kappas: Optional[list] = None,
    acq_optimizer_list: Optional[list] = None,
    use_ehp: bool =True,
    left_device: str = None, 
    right_device: str = None, 
    *, 
    num_rounds: Optional[int] = None,
    exp_dir: Optional[str] = None
):
    print('before', exp_dir)
    exp_dir = exp_dir or EXP_DIR
    print('after', exp_dir)
    embed_path, loaded_data = _get_loaded_data()
    if method == "random":
        assert not use_ehp and kappas is None and acq_optimizer_list is None
    else:
        if not use_ehp:
            assert kappas is None and acq_optimizer_list is None
        else:
            if kappas is None:
                kappas = [.5] if method == "bayes" else [5]
            if acq_optimizer_list is None:
                acq_optimizer_list = ["auto"]
    
    left_device = left_device or "cuda:2"
    right_device = right_device or "cuda:3" 
    if num_rounds is None:
        num_rounds = 100 if method in ['embed', 'bayes'] else 300 
    num_sample = 3 if method in ['embed', 'bayes'] else None        
        
    def _build_params_ehp():
        res_params = []
        for kappa, acq_optimizer, pair, num_topics in product(
            kappas, acq_optimizer_list, model_pairs, [2, 3, 5]
        ):
            params_e = loaded_data[num_topics]
            params_e = attr.evolve(params_e, data_dir=embed_path)
            params = ExpParamsEHP(
                left_name=pair[0],
                right_name=pair[1],
                num_topics=num_topics,
                num_rounds=num_rounds,  # 800
                num_repeats=2,
                questioner_device="cpu",
                left_device=left_device,
                right_device=right_device,
                optimizer=method,
                questioner="gpt3.5",
                num_sample=num_sample,
                kappa=kappa,
                acq_optimizer=acq_optimizer,
            )
            if method == 'embed':
                res_params.append([params, params_e]) 
            else:
                res_params.append(params)
        return res_params

    def _build_params_p2():
        res_params = []
        for pair, num_topics in product(
            model_pairs, [2, 3, 5]
        ): 
            params_e = loaded_data[num_topics]
            params_e = attr.evolve(params_e, data_dir=embed_path)
            
            params = ExpParams_2(
                left_name = pair[0],
                right_name = pair[1],
                num_topics = num_topics,
                num_rounds = num_rounds,#800/300
                num_repeats = 2,
                questioner_device = "cpu",
                left_device = left_device,
                right_device = right_device,
                optimizer = method,
                questioner = "gpt3.5",
                num_sample =num_sample,
            )
            if method == 'embed':
                res_params.append([params, params_e]) 
            else:
                res_params.append(params)
        return res_params
    
    all_params = _build_params_ehp() if use_ehp else _build_params_p2()
    #print(all_params)
    mp = {}
    for i, params in enumerate(all_params):
        if isinstance(params, list):
            output_dir = os.path.join(exp_dir, params[0].to_string(), params[1].to_string())
        else:
            output_dir = os.path.join(exp_dir, params.to_string())
        #print(i, output_dir)
        try:
            mm = max(
                [
                    int(os.path.basename(f)[: -len(".pqt")].split("_")[-1])
                    for f in glob.glob(output_dir + "/*.pqt")
                    if "data.pqt" not in f
                ]
            )
        except Exception as e:
            print("exception", e)
            continue
        mm = min(100, mm) if method in ['bayes', 'embed'] else min(300, mm) 
        
        filename = os.path.join(output_dir, f"data_round_{mm}.pqt")
        mp[i] = filename
    return all_params, mp

def _normalize(df_res, dfb, normalize):
    if normalize:
        df_res['avg_dist'] = df_res['avg_dist'].div(df_res['metric'], axis=0)
    df_res = df_res.set_index(['left', 'right', 'Topic'])
    df_res[dfb.columns] = dfb
    df_res['avg_dist'] = (df_res['avg_dist'] - df_res['mean']).div(df_res['std'], axis=0)
    df_res = df_res[['metric', 'method', 'avg_dist']].reset_index()
    return df_res.set_index(['left', 'right', 'metric', "Topic", "method"]).unstack("Topic").unstack("method").droplevel(0, axis=1)

K_LIST = [10, 30]


def render_table(
    params, 
    mp, 
    col: str = "Distance", 
    k_list: Optional[list] = None, 
    *, 
    standardize: bool =False, 
    normalize: bool=False, 
    dfb: pd.DataFrame=None
):
    if standardize or normalize:
        assert dfb is not None 
    if k_list is None:
        k_list = K_LIST
    entries = []
    for idx, k in product(range(len(params)), k_list):
        a_params = params[idx]
        if isinstance(a_params, list):
            a_params = a_params[0]
        if idx not in mp:
            continue
        df = pd.read_parquet(mp[idx])
        df_ = df[["Topic", col]].groupby("Topic").mean().sort_values(ascending=False, by=col).reset_index(drop=True).cumsum().add_suffix("_r")
        left, right = sorted([a_params.left_name, a_params.right_name]) 

        entries.append({"Topic": a_params.num_topics, "left": left, "right": right, "metric": k, "method": a_params.optimizer, "avg_dist": df_.iloc[k, 0]})
    df_res = pd.DataFrame(entries) 
    if standardize or normalize:
        return _normalize(df_res, dfb, normalize) 
    else:
        return df_res.set_index(['left', 'right', 'metric', "Topic", "method"]).unstack("Topic").unstack("method").droplevel(0, axis=1)

def render_boosting_table(
    params, 
    mp_e, 
    mp_b, 
    k_list: Optional[list] = None,
    *, 
    standardize: bool =False, 
    normalize: bool=False, 
    dfb: pd.DataFrame=None
):
    if standardize or normalize:
        assert dfb is not None 
        
    assert len(mp_e) == len(mp_b) == len(params) 
    if k_list is None:
        k_list = K_LIST
    entries = []
    for idx, k in product(range(len(params)), k_list):
        a_params = params[idx]
        if isinstance(a_params, list):
            a_params = a_params[0]
        df = pd.read_parquet(mp_e[idx])
        df2 = pd.read_parquet(mp_b[idx]) 
        df2.index = df.index + df.index.get_level_values(0).max() + 1

        df = pd.concat([df, df2], axis=0)
        ddd = df[["Topic", "Distance"]].groupby("Topic").mean()
        dff = df.reset_index().set_index("Topic")
        dff[ddd.columns] = ddd
        df_ = dff.reset_index().set_index(["Topic index"])[["Distance"]].groupby("Topic index").max().sort_values(by="Distance", ascending=False).cumsum()
        left, right = sorted([a_params.left_name, a_params.right_name]) 
        entries.append({"Topic": a_params.num_topics, "left": left, "right": right, "metric": k, "method": "boosting", "avg_dist": df_.iloc[k, 0]})
    df_res = pd.DataFrame(entries)
    if standardize or normalize:
        return _normalize(df_res, dfb, normalize) 
    else:
        return df_res.set_index(['left', 'right', 'metric', "Topic", "method"]).unstack("Topic").unstack("method").droplevel(0, axis=1)

def get_mean_std(model_pairs, left_device=None, right_device=None, exp_dir=None):
    method = 'random'
    use_ehp = False
    params, mp = get_path_map(model_pairs, method, use_ehp=use_ehp, left_device=left_device, right_device=right_device, exp_dir=exp_dir)
    # print(mp)
    return _get_mean_std(params, mp)
    #return params, mp

def _get_mean_std(all_params, mp):
    #col = "Distance"
    entries = []
    for idx in range(len(all_params)):
        params = all_params[idx]
        if idx not in mp:
            continue
        df = pd.read_parquet(mp[idx])
        left, right = sorted([params.left_name, params.right_name]) 
        entries.append({"Topic": params.num_topics, "left": left, "right": right, "mean": df['Distance'].mean(), 'std': df['Distance'].std()})
    dfb = pd.DataFrame(entries)
    return dfb.set_index(['left', 'right', 'Topic'])





'''
if __name__ == "__main__": 
    parser = argparse.ArgumentParser(description="run two models.")
    parser.add_argument('--left_name', type=str, required=True)
    parser.add_argument('--right_name', type=str, required=True)
    parser.add_argument('--device_left', type=str, required=True)
    parser.add_argument('--device_right', type=str, required=True)
    parser.add_argument('--num_pairs', type=int, required=True)
    parser.add_argument('--num_q', type=int, required=True)
    parser.add_argument('--path', type=str, required=True)
    args = parser.parse_args()
    left_name = args.left_name
    right_name = args.right_name
    left_device = args.device_left
    right_device = args.device_right
    num_pairs = args.num_pairs
    num_q = args.num_q
    path =args.path
    # mp = {"flant5_large":flant5_large,"flant5_xxl": flant5_xxl, "blenderbot":blenderbot}
    mp = {
    "blenderbot": blenderbot,
    "flant5_large": flant5_large,
    "flant5_xxl": flant5_xxl,
    "gpt2_xl": gpt2_xl,
    "gptj": gptj,
    "dialogpt": dialogpt,
    "gpt_neo": gpt_neo,
    "zephyr_7b": zephyr_7b,
    "llama_7b": llama_7b,
    "llama_13b": llama_13b
    }
    left_name=mp[left_name]
    right_name=mp[right_name]
    print(left_name)
    print("-"*10)
    print(right_name)

    run_exp(
        left_name,
        left_device,
        right_name,
        right_device,
        num_pairs,
        num_q,
        path,
    )
    print(args)
    '''


'''
    parser = argparse.ArgumentParser(description="Create a server.")

    parser.add_argument('--model_name', type=str, required=True, help='name or path of an LLM model ')
    parser.add_argument('--port', type=int, required=True, help='the port for the web server.')
    
    # TODO: next step, not all parameters would be required. 
    parser.add_argument('--device', type=str, required=True, help='which gpu device')
    
    args = parser.parse_args()
    main(args.model_name, args.port, args.device) 

    '''