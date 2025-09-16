#!/bin/bash
echo "Start evaluation with Accelerate (! For T5-BitLinear !)"

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag t5-small-bitlinear-eth-pixel \
    --test \
    --bitlinear

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset hotel \
    --tag t5-small-bitlinear-hotel-pixel \
    --test \
    --bitlinear

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset univ \
    --tag t5-small-bitlinear-univ-pixel \
    --test \
    --bitlinear

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset zara1 \
    --tag t5-small-bitlinear-zara1-pixel \
    --test \
    --bitlinear

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset zara2 \
    --tag t5-small-bitlinear-zara2-pixel \
    --test \
    --bitlinear