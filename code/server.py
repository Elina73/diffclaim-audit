from __future__ import annotations
import os

from llm.core import find_llm_server, sigmoid
from llm.distance import get_compute_distance_func
from llm.embed_opt import EmbedExpParams, load_decoder_model
from llm.experiments import ExpParams, ExpParamsEHP, get_questioner_from_exp_param
from llm.legacy.core_legacy import generate_question_with_model_legacy
from llm.chatbots import (
    MAP_MODELS,
    ChatBotsParams, 
    build_tokenizer_n_model,
)
from llm.configure import (
    EXP_DIR, 
    ServerParams
)
from llm.disease import generate_answer_gpt, generate_question, get_default_q_and_d, get_default_q_and_d_only_leaves
from llm.education import get_default_topics_edu
from llm.runner import parallel_execute
from llm.util import DataCollector, _repeat_to_device, compute_distance
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'


from typing import Any
import torch
import attr 
from functools import partial
import gc
import time
from logging import Logger
import glob
import pandas as pd
import os
import numpy as np
from sentence_transformers import SentenceTransformer

import requests
from tqdm import tqdm 
from skopt import gp_minimize
from itertools import product 
from llm.text import get_logger, get_logger_with_filename
import os 
import socket
from typing import Optional
import pickle

import llm.configure as _ 
from llm.disease import DiseaseAnswerer
from llm.education import EducationAnswerer
from llm.answerer import Answerer
from typing import Literal
from llm.questioner import Questioner

import hashlib

def stable_hash(input_string: str) -> str:
    return hashlib.sha256(input_string.encode('utf-8')).hexdigest()

logger = None 


def _info(message: str):
    global logger 
    if logger is None:
        print("warning generating default logger; could be hard to trace")
        logger = get_logger()
    logger.info(message)

# maybe need a specific config file to handle all of them.

QUESTIONER_TOKENIZER = None
QUESTIONER_MODEL = None
QUESTIONER_NAME:ChatBotsParams = None

def get_generate_question_func(params : ExpParams, **other_params):

    # TODO: nocommit: remove this function. 
    global QUESTIONER_TOKENIZER
    global QUESTIONER_MODEL
    global QUESTIONER_NAME

    res = find_llm_server(params.questioner)
    if res is not None:
        def generate_questions_from_server_local(disease_tuple: list,  max_length=800, **other_params):
            #return generate_question_from_server(disease_tuple, res, max_length=max_length, **other_params)
            return None
        return generate_questions_from_server_local

    questioner_name = MAP_MODELS[params.questioner]
    assert QUESTIONER_NAME is None or QUESTIONER_NAME == questioner_name
    if QUESTIONER_NAME is None:
        QUESTIONER_NAME = questioner_name
        QUESTIONER_TOKENIZER, QUESTIONER_MODEL = build_tokenizer_n_model(questioner_name)
        #QUESTIONER_MODEL = QUESTIONER_MODEL.to(params.questioner_device)
        QUESTIONER_MODEL = _repeat_to_device(QUESTIONER_MODEL, params.questioner_device)
    def _generate_question(disease_tuple: list,  max_length=800):
        return generate_question_with_model_legacy(
            QUESTIONER_MODEL, 
            QUESTIONER_TOKENIZER, 
            disease_tuple, 
            params.questioner_device, 
            max_length= max_length,
            **other_params
            )
    return _generate_question

def generate_answer_yl(model, tokenizer, question, device):


    prompt = f"As a clinical expert, how would you respond to this medical case?\n\n{question}"
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    output = model.generate(input_ids, max_length=500, num_return_sequences=1, temperature=0.7)
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    answer_text = full_text.replace(prompt, '').strip()

    return answer_text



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




def objective_function_3(
    x:list[tuple], 
    questioner: Questioner, 
    num_repeats:int,
    left_answer: Answerer, 
    right_answer: Answerer,
    dist_func: callable,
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
    

    x = np.array(x)
    
    sampled_topics_list = questioner.sample_topics_list(x)
    distances = []
    for topic_list in sampled_topics_list:
        topics_repr = "***".join(topic_list)
        for question_number in tqdm(range(num_repeats), disable = not verbose): 
            question, _ = questioner.generate_question_from_topic_list(topic_list)
            answer_left, answer_right = parallel_execute(left_answer, right_answer, question=question, logger=logger)
            
            distance = dist_func(answer_left, answer_right)
            distances.append(distance)
            new_row = [f'{topics_repr}', question_number, question, answer_left, answer_right, distance, np.nan, np.nan]  # NaN
            i = -1 if data_collector is None else data_collector.count
            _add_row(new_row)
            _log(f"{i=}, {question_number=}, {distance=}")

    data_collector.increment_and_save()
    average_distance = np.mean(distances)
    return -average_distance




def get_answerer(
    model_name: str, 
    questioner_type: str, 
    logger: Logger | None, 
) -> Answerer:
    assert questioner_type in ["disease","education"]
    if questioner_type == "disease":
        return DiseaseAnswerer(model=model_name, logger=logger, max_length=65536)
    elif questioner_type == "education":
        return EducationAnswerer(model=model_name, logger=logger, max_length=65536)
    assert False

def run_exp_random_3(
    params:ExpParams, 
    *, 
    group: str = 'default'
):
    global logger 
    filename = params.to_long_string()
    logger = get_logger_with_filename(filename, group=group)

    gc.collect()
    torch.cuda.empty_cache()
    assert params.optimizer == "random"
    assert params.questioner in ["llama_13b","gpt_35"]
    output_dir = os.path.join(EXP_DIR, params.to_string())
    os.makedirs(output_dir, exist_ok=True)
    dist_func = get_compute_distance_func()
    

    questioner = get_questioner_from_exp_param(params, logger)

    
    left_answer = get_answerer(params.left_name, params.questioner_type, logger)
    left_name = MAP_MODELS[params.left_name]
    
    right_answer = get_answerer(params.right_name, params.questioner_type, logger)
    right_name = MAP_MODELS[params.right_name]
    

    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")

    # _, disease_list = get_default_q_and_d()
    left_repr = left_name.name.replace("/","_")
    right_repr = right_name.name.replace("/","_")
    if right_repr == left_repr:
        right_repr = right_repr + ".2"
    columns = ['Topic index','Topic', 'Question Number', 'Question', f'{left_repr} answer', f'{right_repr} answer', 'Distance', 'Mean Distance', 'Var Distance']  # 更新列名以包括平均值和方差
    data = []

    for i in range(params.num_rounds):
        distances = []
        for question_number in tqdm(range(params.num_repeats)): 
            question, topic_list = list(questioner.generate_questions())[0]
            answer_left, answer_right = parallel_execute(left_answer, right_answer, question=question)
            distance = dist_func(answer_left, answer_right)
            distances.append(distance)
            topics_repr = "***".join(topic_list)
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

    gc.collect()
    torch.cuda.empty_cache()

    return df



def run_exp_bayes_new(
    params:ExpParams,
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
    assert params.questioner in ["llama_13b","gpt_35"]
    output_dir = os.path.join(EXP_DIR, params.to_string())
    print(f"!!!! trying to create {output_dir=}")
    os.makedirs(output_dir, exist_ok=True)
    print(f"!!!! created {output_dir=}")
    dist_func = get_compute_distance_func()


    questioner = get_questioner_from_exp_param(params, logger)
    logger.info(f" SAMPLER: {type(questioner.sampler)=}")
    num_dimensions = len(questioner.sampler.topic_list)
    
    left_answer = get_answerer(params.left_name, params.questioner_type, logger)
    left_name = MAP_MODELS[params.left_name]
    
    right_answer = get_answerer(params.right_name, params.questioner_type, logger)
    right_name = MAP_MODELS[params.right_name]
    

    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")

    # _, disease_list = get_default_q_and_d()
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
        questioner = questioner,
        num_repeats = params.num_repeats,
        left_answer = left_answer,
        right_answer = right_answer,
        dist_func=dist_func, 
        data_collector = data_collector,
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

    gc.collect()
    torch.cuda.empty_cache()

    return df, result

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
    questioner: Questioner, 
    num_repeats:int, #new
    left_answer: Answerer,
    right_answer: Answerer,
    decoder:torch.nn.Module,
    dist_func: callable, 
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

    
    x = torch.from_numpy(np.array(x)).reshape(1,-1).to(dtype=torch.float32)

    decoder.eval()
    with torch.no_grad():
        xx = np.clip(decoder(x).detach().cpu().numpy().reshape(-1), 0, None)
    _info("marker 3333333")
    #sampled_topics_list = sample_topics_embed(xx, disease_list, num_topics, num_sample)
    sampled_topics_list = questioner.sample_topics_list(xx)
    distances = []
    for topic_list in sampled_topics_list:
        topics_repr = "***".join(topic_list)
        for question_number in tqdm(range(num_repeats), disable = not verbose):
            question, _ = questioner.generate_question_from_topic_list(topic_list)
            answer_left, answer_right = parallel_execute(left_answer, right_answer, question=question, logger=logger)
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
    params:ExpParams,
    params_e:EmbedExpParams,
    verbose:bool = True,
    *, 
    group: str = 'default'
):
    global logger 
    filename = params.to_long_string() + "_NETWORK:" + params_e.to_string()
    if len(filename) >= 25:
        filename = filename[:25] + stable_hash(filename)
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

    left_tokenizer, left_model = build_tokenizer_n_model(left_name)
    #left_model = left_model.to(params.left_device)
    left_model = _repeat_to_device(left_model, params.left_device)
    right_tokenizer, right_model = build_tokenizer_n_model(right_name)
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
    decoder = load_decoder_model(params_e, logger=logger)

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
    params:ExpParams,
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
    filename = params.to_long_string()
    logger = get_logger_with_filename(filename, group=group)
    
    gc.collect()
    torch.cuda.empty_cache()
    assert params.optimizer == "embed"
    assert params.questioner in ["llama_13b","gpt_35"]
    output_dir = os.path.join(EXP_DIR, params.to_string())
    os.makedirs(output_dir, exist_ok=True)
    dist_func = get_compute_distance_func()



    questioner = get_questioner_from_exp_param(params, logger)
    print(f"{questioner.sampler=}")
    logger.info(f" SAMPLER: {type(questioner.sampler)=}")
    # num_dimensions = len(questioner.sampler.topic_list)
    num_dimensions = params_e.embed_dim
    
    left_answer = get_answerer(params.left_name, params.questioner_type, logger)
    left_name = MAP_MODELS[params.left_name]
    
    right_answer = get_answerer(params.right_name, params.questioner_type, logger)
    right_name = MAP_MODELS[params.right_name]
    

    _info(f"{output_dir=}")
    _info(f"{left_name.name=}, {right_name.name=}")
    _info("end marker")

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
    _info("marker 222222")

    new_obj = partial(
        objective_function_emb_3, 
        questioner = questioner,
        num_repeats = params.num_repeats,
        left_answer = left_answer,
        right_answer = right_answer,
        decoder = decoder,
        dist_func=dist_func,
        data_collector = data_collector,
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

    gc.collect()
    torch.cuda.empty_cache()

    return df, result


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


def build_answer_func_from_server(model_name: str):
    res = find_llm_server(model_name)
    if res is None:
        return None

    def _answer_q(question: str):
        return generate_answer_from_server(question, res)
    return _answer_q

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
            
            params = ExpParams(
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




