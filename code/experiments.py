from __future__ import annotations
from logging import Logger
from typing import Literal

from llm.disease import DiseaseQuestioner
from llm.education import EducationQuestioner
from llm.sampler import SamplerMethod
import attr
from llm.questioner import Questioner

from llm.util import DataCollector 
import numpy as np
from tqdm import tqdm 

@attr.define(kw_only=True)
class ExpParams:
    #questioner_name:ChatBotsParams
    left_name:str
    right_name:str
    num_topics:int
    num_rounds:int #for random only
    num_repeats:int
    questioner_device:str | None = None
    left_device:str | None = None
    right_device:str | None = None
    optimizer:Literal['random', 'bayes', 'embed'] = "random" # other options: bayes, embed
    questioner:str = "llama_13b" #other options gpt3.5/ llama_13b
    num_sample:int = None

    questioner_type: Literal['disease', 'education'] = attr.field(
        default='education',
        validator=attr.validators.in_(['disease', 'education'])
    )
    def __attrs_post_init__(self):
        if self.optimizer == "random":
            assert self.num_sample is None, "num_sample should be none for **random** policy"


        assert self.left_device is None and self.right_device is None and self.questioner_device is None, (
            "the new version does not load models on the fly; so devices have to be none"
        )

    def to_string(self):
        return "_".join([str(getattr(self, f.name)) for f in attr.fields(self.__class__)])

    def to_long_string(self):
        return "_".join([f"{f.name}:{str(getattr(self, f.name))}" for f in attr.fields(self.__class__)])


def get_questioner_from_exp_param(
    params: ExpParams,
    logger: Logger | None = None
) -> Questioner:
    maker = {
        'education':  EducationQuestioner.make,
        "disease": DiseaseQuestioner.make
    }[params.questioner_type]
    sample_method = {
        "random": SamplerMethod.RANDOM, 
        "bayes": SamplerMethod.BAYES,
        "embed": SamplerMethod.EMBED, 
    }[params.optimizer]

    questioner = maker(
        model=params.questioner,
        logger=logger,
        num_topics=params.num_topics,
        num_samples=params.num_sample or 1,
        sample_method=sample_method, 
    )
    return questioner


@attr.define(kw_only=True)
class ExpParamsEHP(ExpParams):
    kappa: float = 1.96
    acq_optimizer: str = "auto"

    #0521 update : new 2 HPs 
    #initial_points = 5 # 新增的初始点数列表
    #n_iter = 25 # 新增的迭代次数列表


