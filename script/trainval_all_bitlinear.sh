#!/bin/bash
echo "Start training with Accelerate (! For T5-BitLinear !)"


accelerate launch trainval_bitlinear.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag t5-small-bitlinear-eth-pixel

accelerate launch trainval_bitlinear.py \
    --cfg ./config/config-pixel.json \
    --dataset hotel \
    --tag t5-small-bitlinear-hotel-pixel

accelerate launch trainval_bitlinear.py \
    --cfg ./config/config-pixel.json \
    --dataset univ \
    --tag t5-small-bitlinear-univ-pixel

accelerate launch trainval_bitlinear.py \
    --cfg ./config/config-pixel.json \
    --dataset zara1 \
    --tag t5-small-bitlinear-zara1-pixel

accelerate launch trainval_bitlinear.py \
    --cfg ./config/config-pixel.json \
    --dataset zara2 \
    --tag t5-small-bitlinear-zara2-pixel
