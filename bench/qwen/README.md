# Qwen1.5 attention replay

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
