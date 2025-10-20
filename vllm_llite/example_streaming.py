from llm import LLM
from vllm_lite.sampling_params import SamplingParams

# Create an LLM.
llm = LLM(model_name="huggyllama/llama-7b")

# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=256)

# Generate text in a streaming fashion.
prompt = "The future of AI is"
print(f"Prompt: {prompt!r}")
print("Generated text: ", end="")
for token in llm.generate_streaming(prompt, sampling_params):
    print(token, end="", flush=True)
print()
