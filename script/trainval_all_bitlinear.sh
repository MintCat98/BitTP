#!/bin/bash
echo "Start training with Accelerate (! For T5-BitLinear !)"


accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag t5-small-bitlinear-eth-pixel \
    --bitlinear

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset hotel \
    --tag t5-small-bitlinear-hotel-pixel \
    --bitlinear

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset univ \
    --tag t5-small-bitlinear-univ-pixel \
    --bitlinear

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset zara1 \
    --tag t5-small-bitlinear-zara1-pixel \
    --bitlinear

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset zara2 \
    --tag t5-small-bitlinear-zara2-pixel \
    --bitlinear
