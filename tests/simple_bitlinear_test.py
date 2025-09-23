#!/usr/bin/env python3
"""
BitLinear 교체 기능을 테스트하는 스크립트 (수정된 버전)
"""

import torch
import torch.nn as nn
from bitlinear import BitLinear

def test_replace_linear_with_bitlinear(model):
    """모델의 모든 nn.Linear 레이어를 BitLinear 레이어로 재귀적으로 교체합니다."""
    count = 0
    for name, module in model.named_children():
        if len(list(module.children())) > 0:
            count += test_replace_linear_with_bitlinear(module)

        # BitLinear가 nn.Linear를 상속하므로, 정확한 타입을 확인해야 중복 교체를 방지할 수 있습니다.
        # isinstance 대신 type을 사용하여 정확한 클래스 타입을 확인합니다.
        if type(module) is nn.Linear:
            in_features = module.in_features
            out_features = module.out_features

            # 새로운 BitLinear 모듈 생성
            new_module = BitLinear(in_features, out_features, bias=(module.bias is not None))
            
            # 기존 가중치 복사 (옵션)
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
        if isinstance(module, BitLinear):
            count += 1
    return count

# 간단한 테스트 모델 정의
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 20)
        self.layer2 = nn.Linear(20, 30)
        self.sublayers = nn.Sequential(
            nn.Linear(30, 15),
            nn.ReLU(),
            nn.Linear(15, 5)
        )
    
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.sublayers(x)
        return x

if __name__ == "__main__":
    print("BitLinear 교체 테스트 시작...")
    
    # 간단한 모델 생성
    print("간단한 테스트 모델 생성 중...")
    model = SimpleModel()
    
    print(f"교체 전 Linear 레이어 수: {count_linear_layers(model)}")
    print(f"교체 전 BitLinear 레이어 수: {count_bitlinear_layers(model)}")
    print("-" * 30)
    
    # BitLinear로 교체
    print("BitLinear로 교체 중...")
    replaced_count = test_replace_linear_with_bitlinear(model)
    
    print(f"교체된 레이어 수: {replaced_count}")
    print(f"교체 후 Linear 레이어 수: {count_linear_layers(model)}") # 이제 0이 출력됩니다.
    print(f"교체 후 BitLinear 레이어 수: {count_bitlinear_layers(model)}")
    print("-" * 30)
    
    # 간단한 forward pass 테스트
    print("Forward pass 테스트...")
    input_tensor = torch.randn(1, 10)
    
    try:
        with torch.no_grad():
            output = model(input_tensor)
        print("✓ Forward pass 성공!")
        print(f"입력 shape: {input_tensor.shape}")
        print(f"출력 shape: {output.shape}")
    except Exception as e:
        print(f"✗ Forward pass 실패: {e}")
    
    print("테스트 완료!")
