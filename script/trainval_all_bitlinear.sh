#!/bin/bash
echo "Start training with Accelerate (! For T5-quantization-target !)"


accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag t5-small-quantization-target-eth-pixel \
    --quantization-target both

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset hotel \
    --tag t5-small-quantization-target-hotel-pixel \
    --quantization-target both

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset univ \
    --tag t5-small-quantization-target-univ-pixel \
    --quantization-target both

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset zara1 \
    --tag t5-small-quantization-target-zara1-pixel \
    --quantization-target both

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset zara2 \
    --tag t5-small-quantization-target-zara2-pixel \
    --quantization-target both
