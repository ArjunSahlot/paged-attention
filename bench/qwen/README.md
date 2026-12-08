# Qwen1.5 attention replay and generation

Replay the final query of two Qwen1.5-0.5B prompts through the contiguous and paged CUDA kernels. Transformers runs the full prompts in FP32 and supplies the rotated query and keys, the values, and the attention output before projection. The replays check both kernels against that output. The default case uses layer index 5, prompt lengths 59 and 109, and interleaved 16-token pages.

## Run from the repository root

Use Linux x86-64, Python 3.12, CMake 3.24 or newer, the CUDA toolkit, OpenSSL development headers, and an NVIDIA GPU and driver compatible with PyTorch's CUDA 13.2 wheels. The setup below uses `uv`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPAGED_ATTENTION_BUILD_QWEN_REPLAY=ON
cmake --build build --target qwen_replay
uv venv --python 3.12 build/qwen-venv
uv pip install --python build/qwen-venv/bin/python --only-binary :all: -r bench/qwen/requirements.txt
build/qwen-venv/bin/python -B bench/qwen/replay.py > build/qwen-replay.json
```

The first run downloads the base checkpoint and tokenizer at revision `8f445e3628f3500ee69f24e1303c9f10f5342a39`. Use `--model-dir /path/to/snapshot` for an existing local copy of that revision. Use `--library` for a library built outside `build/` and `CUDA_VISIBLE_DEVICES` to select a GPU.

## Read the result

The JSON report records the model source, GPU, software versions, and CUDA library hash. It gives the maximum absolute error against Transformers, per-trial timings, and median microseconds per launch for each kernel. Both comparisons must pass before the timed trials run. CUDA events measure warmed attention launches after both KV layouts have been populated. Model execution, KV writes, and correctness checks happen outside the timed region.

Use `--block-size` to repeat the workload with different pages, or `--trials` and `--launches` to set the timing sample size. The replay measures one layer's attention for two queries.

## Generate a continuation

Use the same build and Python environment to run single-request greedy generation in FP32.

```sh
build/qwen-venv/bin/python -B bench/qwen/generate.py --verify
```

Transformers runs the prompt and selects the first output token. The project's block manager and CUDA kernels handle KV writes and attention in every layer from the second output token onward. With `--verify`, the runner checks the logits and greedy token IDs against stock Transformers with its KV cache.

The default uses the 59-token replay prompt, 16-token pages, and up to 32 new tokens. Use `--prompt`, `--block-size`, and `--max-new-tokens` to change those settings. The continuation streams to stdout and the run summary goes to stderr.

For multiple requests and visualization, use the [batched workload runner](../workloads/README.md).
