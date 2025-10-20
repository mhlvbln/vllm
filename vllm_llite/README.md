# vLLM Lite

This repository contains a lightweight, dependency-lite version of the vLLM inference engine, designed for educational purposes. It aims to reproduce the core performance optimizations of vLLM, such as PagedAttention, in a simplified and easy-to-understand codebase.

## Project Goals

- To provide a minimal, working implementation of a high-performance LLM inference engine.
- To serve as an educational resource for understanding the key components of vLLM.
- To focus on a single model architecture (Llama) to reduce complexity.

## Getting Started

### 1. Set up the Environment

First, install the necessary Python packages:

```bash
pip install torch transformers sentencepiece
```

### 2. Build the CUDA Kernels

Before running the examples, you'll need to build the custom CUDA kernels. Navigate to the `vllm_llite` directory and run the following command:

```bash
python3 setup.py install
```

**Note:** This step requires a working CUDA toolkit installation. If you encounter issues, please ensure that `nvcc` is available in your system's PATH.

### 3. Run the Examples

This repository includes two example scripts to demonstrate the inference engine:

- `example.py`: A simple text generation example.
- `example_streaming.py`: A streaming text generation example.

To run the examples, simply execute the scripts from the `vllm_llite` directory:

```bash
python3 example.py
python3 example_streaming.py
```
