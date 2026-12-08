# paged-attention

ECE 759 final project. rebuilding PagedAttention (the vllm memory trick) from scratch in c++/cuda

## current idea

- llm writes 1 token at a time. attention looks back at every past token's k, v -> kept around in the "kv cache"
- naive way: reserve max length (like 2048 tokens) per request upfront, one contiguous chunk. most of it sits empty -> fewer users fit on the gpu
- paged way: chop memory into fixed blocks (~16 tokens each), hand them out only as a request grows. per-request block table = list of which blocks it owns. basically os virtual memory

## what we're NOT doing

- not implementing a full decoder in c++. attention is the only step that looks at past tokens -> cut it out, test it alone w/ random q/k/v

## build + test

```bash
cmake -B build && cmake --build build
./build/test_attention_cpu && ./build/test_attention_gpu
```

## qwen attention benchmark and demo

The [Qwen1.5 benchmarks](bench/qwen/README.md) compare the CUDA kernels against Transformers and stream real continuations using paged attention during decode.

Run [batched serving workloads](bench/workloads/README.md) to record real Qwen or simulated allocation traces. The [cache viewer](visualizer/README.md) replays those traces and compares page usage side by side.

## layout

```
src/            one header + source per piece 
tests/          test_<piece>, gpu pieces checked against attention_cpu
bench/          kernel benchmarks + plots
visualizer/     browser cache trace viewer
```

## checklist

- [x] 1. cpu attention
- [ ] 2. gpu attention, naive kv (correct, but 1 thread per block -> ~20 of 672 gb/s, needs parallelizing)
- [x] 3. block manager + tests
- [ ] 4. paged attention + write kernel (write done), test matches cpu (proposal core done here) <- next
- [ ] 5. benchmarks
  - [x] kernel bench: cpu + contiguous rows (bench_attention)
  - [ ] paged rows: time_paged (needs 4)
  - [ ] memory sim: make_requests + simulate (bench_memory)
  - [ ] plots: ms + gb/s vs block size, users served + % wasted vs block size
- [ ] 6. slides + report
- [ ] stretch: faster kernel (close to parity with vllm?)
- [x] stretch: side-by-side memory trace viewer (browser)
- [x] stretch: Qwen1.5-0.5B batched generation with the paged CUDA kernel

## demo

- lvl 1: paged attention performance improvement charts, benchmark results, etc.
- lvl 2: play back paged and reserve-max memory maps, including request state and unused slots
- lvl 3: record batched Qwen generation on a GPU and replay the generated text and page allocations together
