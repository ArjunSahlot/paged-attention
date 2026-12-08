# Report benchmarks

Save generated data and figures in the ignored `build-report/` directory.

Run the suite from the repository root. Use the [Qwen FP32 environment](../qwen/README.md) with the [workload validation dependencies](../workloads/requirements.txt), and configure the CMake build in Release mode with `PAGED_ATTENTION_BUILD_QWEN_REPLAY=ON`. Run the CUDA benchmarks sequentially on a GPU with no competing work. Record the GPU, driver, CUDA compiler, and model revision alongside the results.

```sh
cmake --build build --target bench_memory bench_attention bench_prefix_cache qwen_replay
mkdir -p build-report
build/qwen-venv/bin/python -B -m bench.report.capacity
build/bench_attention --report > build-report/kernel.csv
python3 -B -m bench.report.prefix
build/qwen-venv/bin/python -B -m bench.report.qwen_scaling --trials 25 \
  --output build-report/qwen.csv --samples build-report/qwen-samples.json
```

The Python drivers accept explicit binary, library, and output paths. Qwen uses the same pinned checkpoint as the replay benchmark. Pass `--model-dir` to use a local copy of that checkpoint. Install Matplotlib 3.10.9 in the plotting environment and run `python -B -m bench.report.plot --directory build-report` to generate PNG and PDF figures.

## Measurement scopes

- **Capacity.** Identical arrivals and output limits for the paged and reserve-max simulations. Uniform and mixed prompts have the same mean length. Queue-free thresholds are checked one physical page below the first passing budget. The summary also records a reserve-max control using the exact uniform workload's length ceiling. KV slots are converted to MiB using 192 KiB per token across all layers of FP32 Qwen1.5-0.5B.
- **CUDA attention.** Identical seeded tensors and sequence lengths for contiguous, ordered-page, and shuffled-page layouts. Each case passes an output check before timing, warms up, then records seven CUDA-event trials of ten launches. CSV times are milliseconds per launch. Figure ranges show the minimum and maximum across trials.
- **Real Qwen scaling.** Identical 59-token prompts and 32 generated tokens per request. Each offered concurrency is warmed up and measured in rotating order. Throughput includes individual eager prefills and batched paged decode. Latencies use host-observed token delivery, pooled across cohorts in the figure. The first inter-token gap can include prefills for other requests.
- **Prefix reuse.** `prefix-runs/` contains the independent benchmark CSVs. Each row in `prefix.csv` uses the median of three run medians. The timed operation is allocation, cache lookup, and synchronized replay of precomputed KV writes.
