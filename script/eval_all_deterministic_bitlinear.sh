#!/bin/bash
echo "Start evaluation with Accelerate (! For T5-quantization-target !)"


accelerate launch trainval.py \
    --cfg ./config/config-pixel-deterministic.json \
    --dataset eth \
    --tag t5-small-quantization-target-eth-pixel \
    --test \
    --quantization-target both

accelerate launch trainval.py \
    --cfg ./config/config-pixel-deterministic.json \
    --dataset hotel \
    --tag t5-small-quantization-target-hotel-pixel \
    --test \
    --quantization-target both

accelerate launch trainval.py \
    --cfg ./config/config-pixel-deterministic.json \
    --dataset univ \
    --tag t5-small-quantization-target-univ-pixel \
    --test \
    --quantization-target both

accelerate launch trainval.py \
    --cfg ./config/config-pixel-deterministic.json \
    --dataset zara1 \
    --tag t5-small-quantization-target-zara1-pixel \
    --test \
    --quantization-target both

accelerate launch trainval.py \
    --cfg ./config/config-pixel-deterministic.json \
    --dataset zara2 \
    --tag t5-small-quantization-target-zara2-pixel \
    --test \
    --quantization-target both
