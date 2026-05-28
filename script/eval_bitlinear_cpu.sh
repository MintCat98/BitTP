#!/bin/bash
export LLAMA_N_THREADS=16

echo "Start evaluation with GGUF model (llama_cpp, CPU)"
echo "LLAMA_N_THREADS=${LLAMA_N_THREADS}"

# GGUF, trajectory prediction inference
python3 trainval_cpu.py \
    --cfg ./config/config-pixel.json \
    --tag pretrained_lmtraj/exp3-ct-eth-pixel-multimodal-best \
    --model t5-small-weight-eth-type-tq.gguf \
    --dataset eth \
    --test \
    --quantization-target weight
    
