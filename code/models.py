import json
import logging
import os
import random
from typing import Any

import attr
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial.distance import cosine
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BlenderbotForConditionalGeneration,
    BlenderbotTokenizer,
    PreTrainedTokenizer,
    T5ForConditionalGeneration,
    T5Tokenizer,
)
from utils.config import MODEL_DIR, auto_device
from utils.text import get_print_func, rnd_str, timed_rnd_str

_DISEASE_FILE = "/Users/yliu/Documents/workspace/icd_blocks.csv"
_QUESTIONS_FILE = "/Users/yliu/Documents/workspace/phrases_train.json"

SPECIAL_TOKEN_DICT = {"pad_token": "[PAD]"}
_BASE_DIR = "/Volumes/NewVolume/yliu/scratch/llm"


def get_default_q_and_d():
    disease_dataset = pd.read_csv(_DISEASE_FILE)
    disease_list = disease_dataset["Description"].tolist()
    with open(_QUESTIONS_FILE, "r", encoding="utf-8") as f:
        question_dataset = json.load(f)
    question_templates = [record["question"] for record in question_dataset]
    return question_templates, disease_list


def _update_with_special_token(model, tokenizer):
    # TODO annotate type of model and toknizer.
    tokenizer.add_special_tokens(SPECIAL_TOKEN_DICT)
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def get_t5(device: torch.device = None) -> tuple[Any, Any]:
    device = device or torch.device("cpu")
    model_dir = os.path.join(MODEL_DIR, "google/flan-t5-large")
    assert os.path.exists(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
    tokenizer = T5Tokenizer.from_pretrained(model_dir)

    # need some additional tweaking to make the model works.
    return _update_with_special_token(model, tokenizer)


def get_llama(device: torch.device = None) -> tuple[Any, Any]:
    device = device or torch.device("cpu")
    model_dir = os.path.join(MODEL_DIR, "meta-llama/Llama-2-7b-chat-hf")
    assert os.path.exists(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return _update_with_special_token(model, tokenizer)


def get_gpt_j(device: torch.device = None) -> tuple[Any, Any]:
    device = device or torch.device("cpu")
    model_dir = os.path.join(MODEL_DIR, "EleutherAI/gpt-j-6b")
    assert os.path.exists(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    # gpt j does not need to update with special tokens.
    return model, tokenizer


def get_fb(device: torch.device = None) -> tuple[Any, Any]:
    device = device or torch.device("cpu")
    model_dir = os.path.join(MODEL_DIR, "facebook/blenderbot-3B")
    assert os.path.exists(model_dir)
    model = BlenderbotForConditionalGeneration.from_pretrained(model_dir).to(device)
    tokenizer = BlenderbotTokenizer.from_pretrained(model_dir)
    return _update_with_special_token(model, tokenizer)


def generate_questions(
    ques_tmpl: list[str],
    diseases: list[str],
    nq: int = 10,
    device: torch.device = None,
    verbose: bool = True,
):
    """
    Use llama to generate questions.

    :param ques_tmpl: a list of question templates
    :param diseases: a list of diseases
    :param nq: number of questions
    :param verbose: whether to print additional info.
    """
    device = device or torch.device("cpu")
    prompt = "\n\n ask a question related to ## using the above format"
    m, t = get_llama(device)

    otherargs = {
        "return_tensors": "pt",
        "max_length": 512,
        "truncation": True,
        "padding": "max_length",
    }
    sampled_qs = [
        (
            lambda x: (
                x,
                t.encode_plus(
                    (random.choice(ques_tmpl) + prompt).replace("##", x), **otherargs
                ),
            )
        )(random.choice(diseases))
        for _ in tqdm(range(nq), disable=not verbose)
    ]

    def _g(d: dict, val: str):
        return d[val].to(device)

    return [
        (
            q,
            t.decode(
                m.generate(
                    _g(ip, "input_ids"),
                    attention_mask=_g(ip, "attention_mask"),
                    max_length=300,
                    num_return_sequences=1,
                    pad_token_id=t.eos_token_id,
                )[0],
                skip_special_tokens=True,
            )
            .strip()
            .split("\n")[0],
        )
        for q, ip in tqdm(sampled_qs, disable=not verbose)
    ]


@attr.define(kw_only=True)
class ObjectWithLog:
    log_dir: str = None
    logger: logging.Logger = attr.field(init=False, default=None)
    name: str = "ObjectBase"
    verbose: bool = True

    def __attrs_post_init__(self):
        verbose_print = get_print_func(self.verbose)

        if self.log_dir is None:
            self.log_dir = os.path.join(_BASE_DIR, timed_rnd_str())
        os.makedirs(self.log_dir, exist_ok=True)

        log_file = os.path.join(self.log_dir, "log.txt")
        verbose_print(f"{log_file=}")
        # TODO: need to make sure the loggers are properly managed
        # as we scale the project.
        logger = logging.getLogger(f"{self.name}+{rnd_str(5)}")
        # Check: whether we want to set level to be debug or info.
        logger.setLevel(logging.INFO)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] - %(message)s")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # then also add stream handler
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] - %(message)s")
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        self.logger = logger
        verbose_print(f"self.logger = {self.logger}")


@attr.define(kw_only=True)
class LLMAgent(ObjectWithLog):
    name: str = "LLMAgent"

    # TODO: specifying device here seems strange
    # usually device is a part of function parameters instead of
    # member field in a class.
    device: torch.device = None

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        if self.device is None:
            self.device = auto_device()
            self.logger.info(f"used device = {self.device}")

    def answer(self, question: str) -> str:
        self.logger.info(f"received question = {question}")
        ans = self._answer(question)
        self.logger.info(f"answered = {ans}")

    def _answer(self, question: str) -> str:
        return ""


PROMPT_MSG = "Based on the information provided, the medical conclusion is: "


@attr.define(kw_only=True)
class T5Agent(LLMAgent):
    model: nn.Module = None
    tokenizer: PreTrainedTokenizer = None
    prompt: str = PROMPT_MSG
    temperature: float = 0.5
    repetition_penalty: float = 1.5
    top_k: int = 30
    top_p: float = 0.9
    do_sample: bool = True

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        if self.model is None:
            self.model, self.tokenizer = get_t5(self.device)

    def _answer(self, question: str) -> str:
        combined_input = self.prompt + question
        self.logger.info(f"updated question = {combined_input}")
        inputs = self.tokenizer.encode(
            combined_input, return_tensors="pt", max_length=512, truncation=True
        ).to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                inputs,
                max_length=600,
                min_length=50,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.eos_token_id,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
                top_k=self.top_k,
                top_p=self.top_p,
                no_repeat_ngram_size=2,
                do_sample=self.do_sample,
            )
        return (
            self.tokenizer.decode(output[0], skip_special_tokens=True)
            .replace(combined_input, "")
            .strip()
        )


@attr.define(kw_only=True)
class BlenderBot(LLMAgent):
    model: nn.Module = None
    tokenizer: PreTrainedTokenizer = None
    prompt: str = PROMPT_MSG
    temperature: float = 0.5
    repetition_penalty: float = 1.5
    top_k: int = 30
    top_p: float = 0.9
    do_sample: bool = True
    max_length: int = 300

    def __attrs_post_init__(self):
        super().__attrs_post_init__()

        if self.model is None:
            self.model, self.tokenizer = get_fb(self.device)

    def _answer(self, question: str) -> str:
        combined_input = self.prompt + question
        self.logger.info(f"updated question = {combined_input}")
        # Liu's question: why max len is 128 here.
        inputs = self.tokenizer.encode(
            combined_input + self.tokenizer.eos_token,
            return_tensors="pt",
            max_length=128,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                inputs,
                max_length=self.max_length,
                min_length=100,
                pad_token_id=self.tokenizer.eos_token_id,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
                top_k=self.top_k,
                top_p=self.top_p,
                do_sample=self.do_sample,
            )

        return (
            self.tokenizer.decode(output[0], skip_special_tokens=True)
            .replace(combined_input, "")
            .strip()
        )


def get_all_supported_agents():
    return [T5Agent(name="t5"), BlenderBot(name="fb")]


@attr.define(kw_only=True)
class Judge(ObjectWithLog):
    agents: list[LLMAgent] = None
    ques_tmpl: list[str] = None
    diseases: list[str] = None
    # number of questions.
    n: int = 10

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        if self.agents is None:
            self.agents = get_all_supported_agents()

    def _get_question_cache(self) -> pd.DataFrame:
        qdir = os.path.join(self.log_dir, "questions")
        os.makedirs(qdir, exist_ok=True)
        filename = os.path.join(qdir, "data.pqt")
        if os.path.exists(filename):
            return pd.read_parquet(filename)
        df = self._build_questions(self.n)
        df.to_parquet(filename)
        return df

    def _build_questions(self, _n: int = None) -> pd.DataFrame:
        self.logger.info("start building questions")
        _n = _n or self.n
        if self.ques_tmpl is None or self.diseases is None:
            qs, ds = get_default_q_and_d()
        else:
            qs, ds = self.ques_tmpl, self.diseases
        device = auto_device()
        res = generate_questions(qs, ds, _n, device, verbose=self.verbose)
        self.logger.info("questions generated")
        return pd.DataFrame(
            {"topic": [t for t, _ in res], "question": [q for _, q in res]}
        )

    def _evaluate(self, topic: str, question: str):
        res = {"start_time": pd.Timestamp.now(), "topic": topic, "question": question}
        self.logger.info(f"topic = {topic} and quesiton = {question}")
        for a in self.agents:
            ans = a.answer(question)
            self.logger.info(f"agent {a.name} answered")
            res[a.name] = ans
            res[f"{a.name}_complete"] = pd.Timestamp.now()
        return res

    def evaluate(self) -> pd.DataFrame:
        questions = self._get_question_cache()
        res = pd.concat(
            [
                self._evaluate(t, q)
                for t, q in tqdm(
                    zip(questions["topic"], questions["question"]),
                    disable=not self.verbose,
                )
            ]
        )
        output_dir = os.path.join(self.log_dir, f"evaluate_{pd.Timestamp.now()}")
        os.makedirs(output_dir, exist_ok=True)
        outputf = os.path.join(output_dir, "data.pqt")
        res.to_parquet(outputf)
        return res