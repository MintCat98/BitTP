#!/bin/bash
echo "Start evaluation with Accelerate (! For T5 lr=1e-4 models !)"

export BASE_PATH="logs/tensorboard/t5-small/tests-lr/test-lr=1e-4"

# Quantization target: none
accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag ${BASE_PATH}/t5-small-none-eth-pixel_20251019_135856 \
    --test \
    --test_ptq_mode none

# Quantization target: 8bit
accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag ${BASE_PATH}/t5-small-none-eth-pixel_20251019_135856 \
    --test \
    --test_ptq_mode 8bit
    
# Quantization target: 4bit
accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag ${BASE_PATH}/t5-small-none-eth-pixel_20251019_135856 \
    --test \
    --test_ptq_mode 4bit

