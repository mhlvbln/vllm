# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections.abc import Callable, Mapping
from copy import copy
from typing import Any

import torch.nn as nn
from typing_extensions import TypeVar

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig
from vllm.inputs import PromptType
from vllm.logger import init_logger
from vllm.outputs import PoolingRequestOutput, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.tokenizer import AnyTokenizer, init_tokenizer_from_configs
from vllm.sequence import SequenceGroupMetadata
from vllm.model_executor.loader import get_model

logger = init_logger(__name__)

_R = TypeVar("_R", default=Any)


class LLMEngine:
    def __init__(
        self,
        model_config,
        cache_config,
        parallel_config,
        scheduler_config,
        device,
    ) -> None:
        self.model_config = model_config
        self.cache_config = cache_config
        self.parallel_config = parallel_config
        self.scheduler_config = scheduler_config
        self.device = device
        self.model = get_model(model_config)

    def step(self, seq_group_metadata_list: list[SequenceGroupMetadata]) -> list[RequestOutput]:
        output = self.model.execute(seq_group_metadata_list, self.cache_config)
        return output
