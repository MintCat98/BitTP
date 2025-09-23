#!/usr/bin/env python3
"""
Quantization target별 BitLinear 교체 기능을 테스트하는 스크립트
"""

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration, T5Config
from bitlinear import BitLinear
from utils.quantization import replace_linear_with_quantization


def create_test_model():
    """테스트용 간단한 T5 모델을 생성합니다."""
    config = T5Config.from_pretrained("t5-small")
    config.vocab_size = 1000
    config.d_model = 128
    config.d_ff = 512
    config.num_layers = 2
    config.num_heads = 4
    
    model = T5ForConditionalGeneration(config)
    return model


def count_linear_layers(model):
    """모델의 nn.Linear 레이어 개수를 세는 함수"""
    count = 0
    for module in model.modules():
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


def check_bitlinear_attributes(model, expected_weight_measure, expected_activation_measure):
    """BitLinear 레이어들의 속성을 확인하는 함수"""
    bitlinear_modules = []
    for module in model.modules():
        if isinstance(module, BitLinear):
            bitlinear_modules.append(module)
    
    if not bitlinear_modules:
        return False, "BitLinear 레이어가 없습니다."
    
    # 첫 번째 BitLinear 레이어의 속성을 확인 (모든 레이어가 동일할 것으로 예상)
    first_module = bitlinear_modules[0]
    
    # weight_measure 확인 (클래스 이름으로 비교)
    actual_weight_measure = getattr(first_module, 'weight_measure', None)
    actual_weight_measure_name = actual_weight_measure.__class__.__name__ if actual_weight_measure is not None else None
    
    if expected_weight_measure is None:
        if actual_weight_measure is not None:
            return False, f"weight_measure가 다릅니다. 예상: None, 실제: {actual_weight_measure_name}"
    else:
        if actual_weight_measure_name != expected_weight_measure:
            return False, f"weight_measure가 다릅니다. 예상: {expected_weight_measure}, 실제: {actual_weight_measure_name}"
    
    # activation_measure 확인 (클래스 이름으로 비교)
    actual_activation_measure = getattr(first_module, 'activation_measure', None)
    actual_activation_measure_name = actual_activation_measure.__class__.__name__ if actual_activation_measure is not None else None
    
    if expected_activation_measure is None:
        if actual_activation_measure is not None:
            return False, f"activation_measure가 다릅니다. 예상: None, 실제: {actual_activation_measure_name}"
    else:
        if actual_activation_measure_name != expected_activation_measure:
            return False, f"activation_measure가 다릅니다. 예상: {expected_activation_measure}, 실제: {actual_activation_measure_name}"
    
    return True, f"모든 속성이 올바릅니다. weight_measure: {actual_weight_measure_name}, activation_measure: {actual_activation_measure_name}"


def test_quantization_target(target, expected_weight_measure, expected_activation_measure):
    """특정 quantization target에 대한 테스트를 수행합니다."""
    print(f"\n{'='*50}")
    print(f"Testing quantization-target: {target}")
    print(f"{'='*50}")
    
    # 새 모델 생성
    model = create_test_model()
    
    print(f"교체 전 Linear 레이어 수: {count_linear_layers(model)}")
    print(f"교체 전 BitLinear 레이어 수: {count_bitlinear_layers(model)}")
    
    if target == "none":
        # none의 경우 quantization 적용하지 않음
        print("quantization-target이 'none'이므로 교체하지 않습니다.")
        
        # 검증
        linear_count = count_linear_layers(model)
        bitlinear_count = count_bitlinear_layers(model)
        
        if linear_count > 0 and bitlinear_count == 0:
            print("✓ 'none' 테스트 성공: Linear 레이어가 그대로 유지됨")
            return True
        else:
            print(f"✗ 'none' 테스트 실패: Linear={linear_count}, BitLinear={bitlinear_count}")
            return False
    
    else:
        # quantization 적용
        print(f"quantization-target '{target}'로 교체 중...")
        model = replace_linear_with_quantization(model, target=target)
        
        print(f"교체 후 Linear 레이어 수: {count_linear_layers(model)}")
        print(f"교체 후 BitLinear 레이어 수: {count_bitlinear_layers(model)}")
        
        # 검증 1: 모든 Linear 레이어가 BitLinear로 교체되었는지
        linear_count = count_linear_layers(model)
        bitlinear_count = count_bitlinear_layers(model)
        
        if linear_count != 0:
            print(f"✗ 레이어 교체 실패: 여전히 {linear_count}개의 Linear 레이어가 남아있음")
            return False
        
        if bitlinear_count == 0:
            print("✗ 레이어 교체 실패: BitLinear 레이어가 생성되지 않음")
            return False
        
        # 검증 2: BitLinear 속성이 올바른지
        is_valid, message = check_bitlinear_attributes(model, expected_weight_measure, expected_activation_measure)
        
        if is_valid:
            print(f"✓ '{target}' 테스트 성공: {message}")
            
            # 간단한 forward pass 테스트
            try:
                input_ids = torch.randint(0, 1000, (1, 10))
                with torch.no_grad():
                    outputs = model(input_ids=input_ids, decoder_input_ids=input_ids)
                print(f"✓ Forward pass 성공! 출력 shape: {outputs.logits.shape}")
                return True
            except Exception as e:
                print(f"✗ Forward pass 실패: {e}")
                return False
        else:
            print(f"✗ '{target}' 테스트 실패: {message}")
            return False


def main():
    """메인 테스트 함수"""
    print("Quantization Target 테스트 시작...")
    
    # 테스트 케이스 정의
    test_cases = [
        ("none", None, None),  # none의 경우 BitLinear를 사용하지 않으므로 measure는 무관
        ("both", "AbsMean", "AbsMax"),
        ("weight", "AbsMean", None),
        ("activation", None, "AbsMax"),  # activation only의 경우 AbsMax 사용
    ]
    
    results = []
    
    for target, expected_weight_measure, expected_activation_measure in test_cases:
        try:
            success = test_quantization_target(target, expected_weight_measure, expected_activation_measure)
            results.append((target, success))
        except Exception as e:
            print(f"✗ '{target}' 테스트 중 예외 발생: {e}")
            results.append((target, False))
    
    # 결과 요약
    print(f"\n{'='*50}")
    print("테스트 결과 요약")
    print(f"{'='*50}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, success in results if success)
    
    for target, success in results:
        status = "✓ 성공" if success else "✗ 실패"
        print(f"{target:12}: {status}")
    
    print(f"\n총 {total_tests}개 테스트 중 {passed_tests}개 성공")
    
    if passed_tests == total_tests:
        print("🎉 모든 테스트가 성공했습니다!")
    else:
        print(f"❌ {total_tests - passed_tests}개 테스트가 실패했습니다.")
    
    return passed_tests == total_tests


if __name__ == "__main__":
    success = main()
    print(f"\n테스트 완료! {'성공' if success else '실패'}")