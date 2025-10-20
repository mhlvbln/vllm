from llm import LLM
from vllm_lite.sampling_params import SamplingParams

# Create an LLM.
llm = LLM(model_name="huggyllama/llama-7b")

# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# Generate text.
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
outputs = llm.generate(prompts, sampling_params)

# Print the outputs.
for i, output in enumerate(outputs):
    print(f"Prompt: {prompts[i]!r}, Generated text: {output!r}")
