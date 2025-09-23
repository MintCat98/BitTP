#!/bin/bash
echo "Start training with Accelerate (! For T5-quantization-target !)"

QUANTIZATION_TARGET=both  # choice: weight, activation, both
# TODO: 추후 다양한 모델 사이즈로 실험한다면 config내부에 있는 model_name_or_path를 명시적으로 수정
# MODEL_SIZE=t5-small  # choice: t5-small, t5-base, t5-large

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset eth \
    --tag t5-small-$QUANTIZATION_TARGET-eth-pixel \
    --quantization-target $QUANTIZATION_TARGET

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset hotel \
    --tag t5-small-$QUANTIZATION_TARGET-hotel-pixel \
    --quantization-target $QUANTIZATION_TARGET

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset univ \
    --tag t5-small-$QUANTIZATION_TARGET-univ-pixel \
    --quantization-target $QUANTIZATION_TARGET

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset zara1 \
    --tag t5-small-$QUANTIZATION_TARGET-zara1-pixel \
    --quantization-target $QUANTIZATION_TARGET

accelerate launch trainval.py \
    --cfg ./config/config-pixel.json \
    --dataset zara2 \
    --tag t5-small-$QUANTIZATION_TARGET-zara2-pixel \
    --quantization-target $QUANTIZATION_TARGET
