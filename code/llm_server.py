from __future__ import annotations
import os

os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'


import asyncio
import argparse 
import torch
import os
import json
from scipy.spatial.distance import cosine
from sklearn.metrics.pairwise import cosine_similarity
import datetime
#from llm.text import get_logger
from skopt import gp_minimize


import llm.configure as _ 
from llm.configure import (
    _DIRECTORY_DIR, 
    ServerParams
)

from llm.text import get_logger
from fastapi import FastAPI, HTTPException, Body
from uvicorn import Config, Server

import llm.configure as _
from llm.configure import (
    yinan_hf_api_token
)
from llm.chatbots import (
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
    ALL_MODELS,
    build_tokenizer_n_model
)

LOGGER = None


def default_device_map(): 
    # the keys should be params.name, not params.model_path 
    # because the same model (model path) could be potentially loaded to 
    # multiple devices. 
    return {
        "facebook/blenderbot-3B": "cuda:0", 
        "google/flan-t5-large": "cuda:1", 
        "google/flan-t5-xxl": "cuda:2", 
        "meta-llama/Llama-2-7b-chat-hf": "cuda:6",
        "openai-community/gpt2-xl": "cuda:3",
        "EleutherAI/gpt-j-6b": "cuda:4",
        "microsoft/DialoGPT-large": "cuda:1",
        "EleutherAI/gpt-neo-1.3B": "cuda:6",
        "HuggingFaceH4/zephyr-7b-alpha": "cuda:5",
        "meta-llama/Llama-2-13b-chat-hf": "cuda:1"
    }


lock = asyncio.Lock()


def generate_answer(question):
    global use_tokenizer, use_model, USE_DEVICE
    LOGGER.info(f"{use_model_name} received question {question}")

    if use_tokenizer is None or use_model is None: 
        return f"either model or tokenizer not properly initialized {use_tokenizer=}, {use_model=}"

    input_ids = use_tokenizer.encode(question, return_tensors="pt").to(USE_DEVICE)
    output = use_model.generate(input_ids, max_length=500, num_return_sequences=1, temperature=0.7)
    full_text = use_tokenizer.decode(output[0], skip_special_tokens=True)
    answer_text = full_text.replace(question, '').strip()
    LOGGER.info(f"{use_model_name} produced answer {answer_text}")
    return answer_text


app = FastAPI()

@app.post("/generate/")
async def generate_text(payload: dict = Body(...)):
    text = payload.get('text', '')

    async with lock:
        try:
            print('RECEIVED', text)
            #generated_text= generate_answer(text)
            generated_text = await asyncio.to_thread(generate_answer, text)

            return {"generated_text": generated_text}
        except Exception as e:
            LOGGER.error(e)
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/heartbeat/")
async def heartbeat():
    global use_model_name
    return {"status": "alive", 'model_name': use_model_name}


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
}

def main(model_name: str, port: int, device: str, pid: int): 
    global use_tokenizer, use_model, USE_DEVICE, use_model_name
    global LOGGER
    LOGGER = get_logger(f"_____{pid}_{model_name}_{port}_{device}")

    LOGGER.info(f"{model_name=}, {port=}, {device=}")
    use_model_name = model_name

    if device.lower() == 'none': 
        LOGGER.info("convert device to None")
        device = None     
    
    params = MAP_MODELS[model_name]

    try:
        device = device or default_device_map()[params.name] 
    except:
        LOGGER.info("defauult to cpu")
        device="cpu"
    LOGGER.info(f"after updates {model_name=}, {port=}, {device=}")

    tokenizer, model = build_tokenizer_n_model(params, device) 

    LOGGER.info(f"initialized, {model=}, {tokenizer=}, {device=}")
    use_tokenizer, use_model, USE_DEVICE = tokenizer, model, device 
    config = Config(app=app, host="127.0.0.1", port=port, log_level="info")
    server = Server(config)
    LOGGER.info("running the server")
    server.run()

# TODO: remove this part if verified correct. 
# @attr.define(kw_only=True)
# class ServerParams:
#   port:int
#    device:str
#    model_name:str

if __name__ == "__main__": 
    os.environ['OPENBLAS_NUM_THREADS'] = '4'
    os.environ['OMP_NUM_THREADS'] = '4'
    os.makedirs(_DIRECTORY_DIR, exist_ok=True)
    parser = argparse.ArgumentParser(description="Create a server.")

    parser.add_argument('--config_name', type=str, required=True, help='configeration file in json')
    args = parser.parse_args()
    print(args)
    with open(args.config_name, 'r') as file:
        data = json.load(file)
    params = ServerParams(**data)
    print(params)
    # Get the current process ID
    pid = os.getpid()
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    filename = os.path.join(_DIRECTORY_DIR, f"{pid}_{timestamp}.json")
    with open(filename, 'w') as file:
        json.dump(data, file, indent=4)

    main(params.model_name, params.port, params.device, pid) 

