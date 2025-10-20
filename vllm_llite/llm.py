from transformers import LlamaTokenizer
from vllm_lite.v1.engine.llm_engine import LLMEngine
from vllm_lite.config import ModelConfig, CacheConfig, ParallelConfig, SchedulerConfig
from vllm_lite.sequence import SequenceGroupMetadata, SequenceData
from vllm_lite.sampling_params import SamplingParams


class LLM:
    def __init__(self, model_name: str):
        self.tokenizer = LlamaTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        model_config = ModelConfig(model_name, "llama", "torch.float16", 1)
        cache_config = CacheConfig(4, 1.0, 128, "auto")
        parallel_config = ParallelConfig(1, 1)
        scheduler_config = SchedulerConfig(10, 1)
        device = "cuda"

        self.llm_engine = LLMEngine(
            model_config=model_config,
            cache_config=cache_config,
            parallel_config=parallel_config,
            scheduler_config=scheduler_config,
            device=device,
        )

    def generate(self, prompts: list[str], sampling_params: SamplingParams) -> list[str]:
        outputs = []
        for i, prompt in enumerate(prompts):
            input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to("cuda")
            seq_group_metadata = SequenceGroupMetadata(
                request_id=str(i),
                is_prompt=True,
                seq_data={0: SequenceData(input_ids[0])},
                sampling_params=sampling_params,
                block_tables={0: [1]},
            )

            while True:
                output = self.llm_engine.step([seq_group_metadata])
                if output[0].sequences[0].is_finished():
                    break
                seq_group_metadata.is_prompt = False

            generated_text = self.tokenizer.decode(
                output[0].sequences[0].get_token_ids(), skip_special_tokens=True
            )
            outputs.append(generated_text)
        return outputs

    def generate_streaming(self, prompt: str, sampling_params: SamplingParams):
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to("cuda")
        seq_group_metadata = SequenceGroupMetadata(
            request_id="0",
            is_prompt=True,
            seq_data={0: SequenceData(input_ids[0])},
            sampling_params=sampling_params,
            block_tables={0: [1]},
        )

        while True:
            output = self.llm_engine.step([seq_group_metadata])
            token_id = output[0].sequences[0].get_token_ids()[-1]
            token = self.tokenizer.decode(token_id)
            yield token
            if output[0].sequences[0].is_finished():
                break
            seq_group_metadata.is_prompt = False
