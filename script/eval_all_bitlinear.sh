#!/bin/bash
echo "Start evaluation with Accelerate (! For T5 lr=1e-4 models !)"

export BASE_PATH="logs/tensorboard/t5-small/tests-lr/test-lr=1e-4"

# Quantization target: none
accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag ${BASE_PATH}/t5-small-none-eth-pixel_20251019_135856 \
    --test \
    --quantization-target none

# Quantization target: both
accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag ${BASE_PATH}/t5-small-both-eth-pixel_20251017_223458 \
    --test \
    --quantization-target both

# Quantization target: weight
accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag ${BASE_PATH}/t5-small-weight-eth-pixel_20251017_223058 \
    --test \
    --quantization-target weight

# Quantization target: activation
accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag ${BASE_PATH}/t5-small-activation-eth-pixel_20251017_223124 \
    --test \
    --quantization-target activation