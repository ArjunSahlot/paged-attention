# Serving workloads and traces

The batched Qwen runner and CPU simulator consume the same [workload format](workload.schema.json). The [demo workload](demo.json) has four prompts arriving at different ticks. The GPU runner checks the declared prompt token count with Qwen's tokenizer. The simulator uses that count and the configured output limit. Both represent the budget in `pageCount` physical pages of `pageSize` token slots. `reserveTokens` sets the per-request reservation in the reserve-max simulation.

## Generate traces

Build the `qwen_replay` and `bench_memory` targets and set up the benchmark [Python environment](../qwen/README.md). Run these commands from the repository root.

```sh
cmake --build build --target qwen_replay bench_memory
uv pip install --python build/qwen-venv/bin/python --only-binary :all: -r bench/workloads/requirements.txt
build/qwen-venv/bin/python -B -m bench.qwen.batch bench/workloads/demo.json \
  --verify --output build/demo-paged.json
build/qwen-venv/bin/python -B -m bench.workloads.simulate bench/workloads/demo.json \
  --policy reserve-max --output build/demo-reserve-max.json
```

For the GPU runner, pass `--model-dir` to use a local model snapshot, and `--library` if the bridge is outside `build/`. `--verify` compares every emitted token and its logits against an independent stock Qwen run for that request. Omit it when collecting timings, since per-token verification adds synchronization. For the simulator, pass `--policy paged` to model paged allocation or `--binary` to select another `bench_memory` build.

Both producers write a validated [trace](trace.schema.json) and return a failing exit status on capacity exhaustion. A capacity trace keeps the frames collected so far and describes the failure. The real runner makes one decode call for all active rows per tick, with their own positions and block tables. Its admission check leaves enough pages for that tick's active batch. The CPU simulator models preemption and release under pressure.

## Read the trace

Each frame records the request state, actual KV lengths and physical page IDs, generated token counts, and decoded text when available. The batch lists requests that decoded on that tick, including ones that finished and released their pages during it. A generated token enters KV when it is used as an input on the next tick. Measured elapsed time is relative to runner start, and first-token latency is relative to each request's arrival. These times include trace collection. Simulated frames use logical ticks and omit wall-clock timing.

Open a trace in the [viewer](../../visualizer/README.md) to inspect page ownership and replay changes. Compare two compatible traces to see how cache usage changes across policies or page sizes.
