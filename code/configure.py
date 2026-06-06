

from __future__ import annotations


import socket
import sys 
import os 
import openai 
import attr

# Secrets are read from the environment (do NOT hardcode keys — repo is released as an artifact).
# Set OPENAI_API_KEY and HF_API_TOKEN in your environment before running.
api_key = os.environ.get("OPENAI_API_KEY", "")
openai.api_key = api_key
yinan_hf_api_token = os.environ.get("HF_API_TOKEN", "")
print("open ai keys set up" if api_key else "WARNING: OPENAI_API_KEY not set in environment")

if socket.gethostname().startswith('bmidb0'):
    sys.path.append('/home/yinan/workspace/ml_code2/ml')
elif socket.gethostname().startswith('gpu'):
    sys.path.append("/home/yliu4/scratch/git_code/ml")
else:  # lambda machine. 
    print("appending lambda")
    sys.path.append("/home/ubuntu/store-llm-data/scratch/ml")
    

if socket.gethostname().startswith('bmidb0'):
    USE_DIR = "/home/yinan/workspace/ml_code2/ml/data" 
elif socket.gethostname().startswith('gpu'):
    USE_DIR = "/home/yliu4/"
else: # lambda
    # /home/ubuntu/store-llm-data/scratch/ml
    USE_DIR = "/home/ubuntu/store-llm-data/scratch/ml/data" 


if socket.gethostname().startswith('bmidb0'):
    raise NotImplementedError("check db0 then implement this part")
elif socket.gethostname().startswith('gpu'):
    _SCRATCH_DIR = "/home/yliu4/scratch/"
else: # lambda
    _SCRATCH_DIR =  "/home/ubuntu/store-llm-data/scratch/"

_DIRECTORY_DIR = f"{_SCRATCH_DIR}/active_server"
_STUB_DIR = f"{_SCRATCH_DIR}/stub_active_server"
_DIRECTORY_ST_DIR = f"{_SCRATCH_DIR}/st_active_server"



if socket.gethostname().startswith('bmidb0'):
    raise NotImplementedError("check with db0 then write this piece")
elif socket.gethostname().startswith('gpu'):
    EXP_DIR = '/home/yliu4/scratch/exp'
else: # lambda
    # /home/ubuntu/store-llm-data/scratch/ml
    EXP_DIR = "/home/ubuntu/store-llm-data/scratch/exp" 
    
    

@attr.define(kw_only=True, frozen=True)
class ServerParams:
    port:int
    device:str
    model_name:str


@attr.define(kw_only=True, frozen=True)
class SentenceTransformerServerParams:
    port:int
    device:str
