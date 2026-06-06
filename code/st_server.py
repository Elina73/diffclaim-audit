
from scipy.spatial.distance import cosine
from fastapi import FastAPI, HTTPException, Body
import sys
import socket 

if socket.gethostname().startswith('bmidb0'):
    sys.path.append('/home/yinan/workspace/ml_code2/ml')
elif socket.gethostname().startswith('gpu'):
    sys.path.append("/home/yliu4/scratch/git_code/ml")
else:  # lambda machine. 
    print("appending lambda")
    sys.path.append("/home/ubuntu/store-llm-data/scratch/ml")
    


from llm.text import get_logger
from sentence_transformers import SentenceTransformer
from uvicorn import Config, Server
import attr 
import os
import argparse
import json
import datetime


def compute_distance(answer1, answer2):
    global use_model
    embeddings = use_model.encode([answer1, answer2])
    return cosine(embeddings[0], embeddings[1])


LOGGER = None 

app = FastAPI()

@app.post("/generate/")
async def generate_text(payload: dict = Body(...)):
    answer1 = payload.get('left', '')
    answer2 = payload.get('right', '')

    try:
        print(f'RECEIVED {answer1=}, {answer2=}', )
        distance = compute_distance(answer1, answer2)
        
        return {"generated_text": distance}
    except Exception as e:
        LOGGER.error(e)
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/heartbeat/")
async def heartbeat():
    return {"status": "alive"}

def main(port: int, device: str, pid: int):
    global use_model
    global LOGGER
    LOGGER = get_logger(f"____sentencetransformer_{pid}_{port}_{device}")

    LOGGER.info(f"{port=}, {device=}")
    
    if device.lower() == 'none': 
        LOGGER.info("convert device to cpu")
        device = "cpu"

    use_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    
    LOGGER.info(f"initialized, {use_model=}, {device=}")
    config = Config(app=app, host="127.0.0.1", port=port, log_level="info")
    server = Server(config)
    LOGGER.info("running the server")
    server.run()


@attr.define(kw_only=True)
class SentenceTransformerServerParams:
    port:int
    device:str

if socket.gethostname().startswith('bmidb0'):
    raise NotImplementedError("check db0 then implement this part")
elif socket.gethostname().startswith('gpu'):
    _SCRATCH_DIR = "/home/yliu4/scratch/"
else: # lambda
    _SCRATCH_DIR =  "/home/ubuntu/store-llm-data/scratch/"

_DIRECTORY_DIR = f"{_SCRATCH_DIR}/st_active_server"

if __name__ == "__main__": 
    #os.environ['OPENBLAS_NUM_THREADS'] = '4'
    #os.environ['OMP_NUM_THREADS'] = '4'
    os.makedirs(_DIRECTORY_DIR, exist_ok=True)
    parser = argparse.ArgumentParser(description="Create a server.")

    parser.add_argument('--config_name', type=str, required=True, help='configeration file in json')

    args = parser.parse_args()
    print(args)
    with open(args.config_name, 'r') as file:
        data = json.load(file)
    params = SentenceTransformerServerParams(**data)
    print(params)
    # Get the current process ID
    pid = os.getpid()
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    filename = os.path.join(_DIRECTORY_DIR, f"{pid}_{timestamp}.json")
    with open(filename, 'w') as file:
        json.dump(data, file, indent=4)

    main(params.port, params.device, pid) 
