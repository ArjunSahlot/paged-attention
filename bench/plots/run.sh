#!/usr/bin/env bash
# Rebuilds the two data programs, regenerates every CSV in data/, and redraws figures/.
# Needs nvcc (CUDA 12+) and uv. Takes about a minute, mostly the kernel sweep.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data figures bin
g++ -O2 -std=c++17 -I../../src serving_sim.cpp ../../src/block_manager.cpp -o bin/serving_sim
nvcc -O3 -std=c++17 -arch=native -I../../src kernel_sweep.cu \
    ../../src/attention_gpu.cu ../../src/paged_attention.cu ../../src/attention_cpu.cpp -o bin/kernel_sweep
bin/serving_sim data
bin/kernel_sweep data
uv run -q --with matplotlib --with numpy --with pandas make_plots.py data figures
