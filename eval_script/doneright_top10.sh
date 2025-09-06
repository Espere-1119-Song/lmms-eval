#!/usr/bin/env bash
set -euo pipefail

# Run DoneRight (Qwen2.5-VL + MixNSA) on small slices of benchmarks (first 10 items).
# Mirrors eval_script/doneright.sh but adds --limit 10 and writes to separate output dirs.

export CUDA_LAUNCH_BLOCKING=1
export TORCH_USE_CUDA_DSA=1

# Optional: enable NSA gate logging to save gates for visualization
export NSA_LOG_GATES=1
export NSA_LOG_GATES_PATH="nsa_results/vsibench_top10/gates_mixnsa.npz"

# 4 FPS
accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model doneright \
    --model_args=pretrained=ckpt/mixnsa/checkpoint-17800,max_pixels=50176,interleave_visuals=False,fps=4,attn_implementation=flash_attention_2 \
    --tasks vsibench \
    --verbosity=DEBUG \
    --batch_size 1 \
    --limit 1 \
    --output_path nsa_results/vsibench_top10/4fps
