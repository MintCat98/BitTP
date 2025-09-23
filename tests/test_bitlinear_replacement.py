#!/usr/bin/env python3
"""
BitLinear 교체 기능을 테스트하는 스크립트 (수정된 버전)
"""

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration, T5Config
from bitlinear import BitLinear

def test_replace_linear_with_bitlinear(model):
    """모델의 모든 nn.Linear 레이어를 BitLinear 레이어로 재귀적으로 교체합니다."""
    count = 0
    for name, module in model.named_children():
        if len(list(module.children())) > 0:
            count += test_replace_linear_with_bitlinear(module)

        # 정확한 타입 체크
        if type(module) is nn.Linear:
            in_features = module.in_features
            out_features = module.out_features

            new_module = BitLinear(in_features, out_features, bias=(module.bias is not None))
            
            with torch.no_grad():
                new_module.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    new_module.bias.data.copy_(module.bias.data)
            
            setattr(model, name, new_module)
            count += 1
    return count

def count_linear_layers(model):
    """모델의 nn.Linear 레이어 개수를 세는 함수 (수정됨)"""
    count = 0
    for module in model.modules():
        # isinstance 대신 type으로 정확한 클래스 타입을 확인합니다.
        if type(module) is nn.Linear:
            count += 1
    return count

def count_bitlinear_layers(model):
    """모델의 BitLinear 레이어 개수를 세는 함수"""
    count = 0
    for module in model.modules():
        # BitLinear는 자식 클래스가 없으므로 isinstance를 사용해도 괜찮습니다.
        if isinstance(module, BitLinear):
            count += 1
    return count

if __name__ == "__main__":
    print("BitLinear 교체 테스트 시작...")
    
    # T5-small model 생성 (테스트용)
    config = T5Config.from_pretrained("t5-small")
    config.vocab_size = 1000
    config.d_model = 128
    config.d_ff = 512
    config.num_layers = 2
    config.num_heads = 4
    
    print("T5-small model 생성 중...")
    model = T5ForConditionalGeneration(config)
    
    print(f"교체 전 Linear 레이어 수: {count_linear_layers(model)}")
    print(f"교체 전 BitLinear 레이어 수: {count_bitlinear_layers(model)}")
    print("-" * 30)
    
    # BitLinear로 교체
    print("BitLinear로 교체 중...")
    replaced_count = test_replace_linear_with_bitlinear(model)
    
    print(f"교체된 레이어 수: {replaced_count}")
    print(f"교체 후 Linear 레이어 수: {count_linear_layers(model)}")      # 이제 0이 출력됩니다.
    print(f"교체 후 BitLinear 레이어 수: {count_bitlinear_layers(model)}")
    print("-" * 30)

    # 간단한 forward pass 테스트
    print("Forward pass 테스트...")
    input_ids = torch.randint(0, 1000, (1, 10))
    
    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, decoder_input_ids=input_ids)
        print("✓ Forward pass 성공!")
        print(f"출력 shape: {outputs.logits.shape}")
    except Exception as e:
        print(f"✗ Forward pass 실패: {e}")
    
    print("테스트 완료!")
