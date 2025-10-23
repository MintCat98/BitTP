#!/usr/bin/env python3
"""
Quantization 설정 저장/로드 기능을 테스트하는 스크립트

이 테스트는 다음을 검증합니다:
1. quantization_config.json 파일 저장 기능
2. 저장된 설정을 정확히 로드하는 기능
3. 다양한 quantization_target 옵션 (both, weight, activation)
4. 파일이 없을 때의 fallback 동작
"""

import json
import os
import shutil
import tempfile
import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration, T5Config
from bitlinear import BitLinear

# 프로젝트 루트를 sys.path에 추가
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.quantization import (
    save_quantization_config,
    load_quantization_config,
    replace_linear_with_quantization,
    save_quantized_model_pytorch,
    load_quantized_model_pytorch
)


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


def test_save_and_load_config():
    """quantization config 저장 및 로드 테스트"""
    print("=" * 60)
    print("테스트 1: Quantization Config 저장/로드")
    print("=" * 60)
    
    # 임시 디렉토리 생성
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"임시 디렉토리: {temp_dir}")
        
        # 테스트할 설정들
        test_cases = [
            {"use_quantization": True, "quantization_target": "both"},
            {"use_quantization": True, "quantization_target": "weight"},
            {"use_quantization": True, "quantization_target": "activation"},
            {"use_quantization": False, "quantization_target": "both"},
        ]
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n테스트 케이스 {i}: {test_case}")
            
            # 저장
            save_quantization_config(
                temp_dir,
                test_case["use_quantization"],
                test_case["quantization_target"]
            )
            
            # 파일 존재 확인
            config_file = os.path.join(temp_dir, "quantization_config.json")
            assert os.path.exists(config_file), f"✗ 설정 파일이 생성되지 않았습니다: {config_file}"
            print(f"✓ 설정 파일 생성 확인")
            
            # 로드
            loaded_config = load_quantization_config(temp_dir)
            
            # 검증
            assert loaded_config is not None, "✗ 설정을 로드하지 못했습니다"
            assert loaded_config["use_quantization"] == test_case["use_quantization"], \
                f"✗ use_quantization 불일치: {loaded_config['use_quantization']} != {test_case['use_quantization']}"
            
            if test_case["use_quantization"]:
                assert loaded_config["quantization_target"] == test_case["quantization_target"], \
                    f"✗ quantization_target 불일치: {loaded_config['quantization_target']} != {test_case['quantization_target']}"
            
            print(f"✓ 설정 로드 및 검증 성공")
            
            # 파일 삭제 (다음 테스트를 위해)
            os.remove(config_file)
    
    print("\n" + "=" * 60)
    print("테스트 1 완료: 모든 케이스 통과 ✓")
    print("=" * 60)


def test_load_nonexistent_config():
    """존재하지 않는 config 파일 로드 테스트"""
    print("\n" + "=" * 60)
    print("테스트 2: 존재하지 않는 Config 파일 로드")
    print("=" * 60)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"임시 디렉토리: {temp_dir}")
        
        # 존재하지 않는 config 로드 시도
        loaded_config = load_quantization_config(temp_dir)
        
        # None이 반환되어야 함
        assert loaded_config is None, "✗ 존재하지 않는 파일에 대해 None을 반환하지 않았습니다"
        print("✓ 존재하지 않는 파일에 대해 None 반환 확인")
    
    print("\n" + "=" * 60)
    print("테스트 2 완료: 통과 ✓")
    print("=" * 60)


def test_quantization_with_saved_config():
    """저장된 config를 사용한 실제 quantization 적용 테스트"""
    print("\n" + "=" * 60)
    print("테스트 3: 저장된 Config를 사용한 모델 Quantization")
    print("=" * 60)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"임시 디렉토리: {temp_dir}")
        
        # 작은 T5 모델 생성
        print("\n소형 T5 모델 생성 중...")
        config = T5Config(
            vocab_size=1000,
            d_model=64,
            d_ff=256,
            num_layers=2,
            num_heads=2,
        )
        model = T5ForConditionalGeneration(config)
        
        original_linear_count = count_linear_layers(model)
        print(f"원본 모델의 Linear 레이어 수: {original_linear_count}")
        
        # 테스트할 quantization target들
        targets = ["both", "weight", "activation"]
        
        for target in targets:
            print(f"\n--- Quantization Target: {target} ---")
            
            # 1. Config 저장
            save_quantization_config(temp_dir, True, target)
            print(f"✓ Config 저장 완료")
            
            # 2. 새로운 모델 생성 (실제 상황과 유사하게)
            model = T5ForConditionalGeneration(config)
            print(f"✓ 새 모델 생성 (Linear 레이어: {count_linear_layers(model)}개)")
            
            # 3. Config 로드
            loaded_config = load_quantization_config(temp_dir)
            assert loaded_config is not None, "✗ Config 로드 실패"
            print(f"✓ Config 로드 완료: {loaded_config}")
            
            # 4. Quantization 적용
            if loaded_config["use_quantization"]:
                model = replace_linear_with_quantization(
                    model,
                    loaded_config["quantization_target"]
                )
                print(f"✓ Quantization 적용 완료")
            
            # 5. 검증
            linear_count = count_linear_layers(model)
            bitlinear_count = count_bitlinear_layers(model)
            
            print(f"변환 후 Linear 레이어: {linear_count}개")
            print(f"변환 후 BitLinear 레이어: {bitlinear_count}개")
            
            # Linear가 모두 BitLinear로 변환되었는지 확인
            assert linear_count == 0, f"✗ Linear 레이어가 남아있습니다: {linear_count}개"
            assert bitlinear_count == original_linear_count, \
                f"✗ BitLinear 레이어 수 불일치: {bitlinear_count} != {original_linear_count}"
            print(f"✓ 모든 Linear가 BitLinear로 변환 확인")
            
            # 6. Forward pass 테스트
            print("Forward pass 테스트...")
            input_ids = torch.randint(0, 1000, (1, 8))
            try:
                with torch.no_grad():
                    outputs = model(input_ids=input_ids, decoder_input_ids=input_ids)
                print(f"✓ Forward pass 성공! (출력 shape: {outputs.logits.shape})")
            except Exception as e:
                raise AssertionError(f"✗ Forward pass 실패: {e}")
            
            # Config 파일 삭제 (다음 테스트를 위해)
            os.remove(os.path.join(temp_dir, "quantization_config.json"))
    
    print("\n" + "=" * 60)
    print("테스트 3 완료: 모든 target 통과 ✓")
    print("=" * 60)


def test_integration_scenario():
    """실제 학습/평가 시나리오 시뮬레이션"""
    print("\n" + "=" * 60)
    print("테스트 4: 실제 학습/평가 시나리오 시뮬레이션")
    print("=" * 60)
    
    with tempfile.TemporaryDirectory() as checkpoint_dir:
        print(f"체크포인트 디렉토리: {checkpoint_dir}")
        
        # === 학습 단계 시뮬레이션 ===
        print("\n[학습 단계 시뮬레이션]")
        
        # 1. 모델 생성 및 quantization 적용
        print("1. 모델 생성...")
        config = T5Config(
            vocab_size=1000,
            d_model=64,
            d_ff=256,
            num_layers=2,
            num_heads=2,
        )
        train_model = T5ForConditionalGeneration(config)
        print(f"   Linear 레이어: {count_linear_layers(train_model)}개")
        
        # 2. Quantization 적용 (학습 시)
        print("2. Quantization 적용 (target=both)...")
        train_model = replace_linear_with_quantization(train_model, "both")
        print(f"   BitLinear 레이어: {count_bitlinear_layers(train_model)}개")
        
        # 3. 모델 저장 (실제로는 save_pretrained, 여기서는 config만)
        print("3. Quantization config 저장...")
        save_quantization_config(checkpoint_dir, True, "both")
        
        # 학습된 모델의 상태 저장 (시뮬레이션)
        model_state = {
            "linear_count": count_linear_layers(train_model),
            "bitlinear_count": count_bitlinear_layers(train_model),
        }
        print(f"   학습 모델 상태: {model_state}")
        
        # === 평가 단계 시뮬레이션 ===
        print("\n[평가 단계 시뮬레이션]")
        
        # 1. 새로운 모델 로드 (실제로는 from_pretrained)
        print("1. 모델 로드 (from_pretrained 시뮬레이션)...")
        eval_model = T5ForConditionalGeneration(config)
        print(f"   로드 직후 Linear 레이어: {count_linear_layers(eval_model)}개")
        print(f"   로드 직후 BitLinear 레이어: {count_bitlinear_layers(eval_model)}개")
        
        # 2. Config 로드 및 자동 적용
        print("2. Quantization config 자동 로드...")
        saved_config = load_quantization_config(checkpoint_dir)
        assert saved_config is not None, "✗ Config 로드 실패"
        print(f"   로드된 설정: {saved_config}")
        
        # 3. Quantization 자동 적용
        if saved_config["use_quantization"]:
            print(f"3. Quantization 자동 적용 (target={saved_config['quantization_target']})...")
            eval_model = replace_linear_with_quantization(
                eval_model,
                saved_config["quantization_target"]
            )
        
        eval_state = {
            "linear_count": count_linear_layers(eval_model),
            "bitlinear_count": count_bitlinear_layers(eval_model),
        }
        print(f"   평가 모델 상태: {eval_state}")
        
        # === 검증 ===
        print("\n[검증]")
        
        # 학습과 평가 모델의 구조가 동일한지 확인
        assert model_state["linear_count"] == eval_state["linear_count"], \
            "✗ Linear 레이어 수 불일치"
        assert model_state["bitlinear_count"] == eval_state["bitlinear_count"], \
            "✗ BitLinear 레이어 수 불일치"
        
        print("✓ 학습 모델과 평가 모델의 구조 일치 확인")
        print(f"✓ 모두 {eval_state['bitlinear_count']}개의 BitLinear 레이어 보유")
        
        # Forward pass 일관성 테스트
        print("\n[Forward Pass 일관성 테스트]")
        input_ids = torch.randint(0, 1000, (1, 8))
        
        with torch.no_grad():
            train_output = train_model(input_ids=input_ids, decoder_input_ids=input_ids)
            eval_output = eval_model(input_ids=input_ids, decoder_input_ids=input_ids)
        
        print(f"✓ 학습 모델 출력 shape: {train_output.logits.shape}")
        print(f"✓ 평가 모델 출력 shape: {eval_output.logits.shape}")
        assert train_output.logits.shape == eval_output.logits.shape, \
            "✗ 출력 shape 불일치"
        print("✓ 출력 shape 일치 확인")
    
    print("\n" + "=" * 60)
    print("테스트 4 완료: 시나리오 시뮬레이션 통과 ✓")
    print("=" * 60)


def test_pytorch_save_load():
    """PyTorch 형식 저장/로드 테스트 (BitLinear 아키텍처 보존)"""
    print("\n" + "=" * 60)
    print("테스트 5: PyTorch 형식 저장/로드 (BitLinear 보존)")
    print("=" * 60)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"임시 디렉토리: {temp_dir}")
        
        # 1. 모델 생성 및 quantization
        print("\n1. 모델 생성 및 quantization 적용...")
        config = T5Config(
            vocab_size=1000,
            d_model=64,
            d_ff=256,
            num_layers=2,
            num_heads=2,
        )
        original_model = T5ForConditionalGeneration(config)
        original_model = replace_linear_with_quantization(original_model, "both")
        print(f"   BitLinear 레이어: {count_bitlinear_layers(original_model)}개")
        
        # 2. PyTorch 형식으로 저장
        print("2. PyTorch 형식으로 저장...")
        save_quantized_model_pytorch(original_model, temp_dir, True, "both")
        
        # 3. 새 모델 생성 (아키텍처만)
        print("3. 새 모델 생성 (아키텍처 구성)...")
        new_model = T5ForConditionalGeneration(config)
        new_model = replace_linear_with_quantization(new_model, "both")
        
        # 4. PyTorch 체크포인트 로드
        print("4. PyTorch 체크포인트 로드...")
        loaded_model, quant_config = load_quantized_model_pytorch(new_model, temp_dir)
        
        # 5. 검증
        assert loaded_model is not None, "✗ 모델 로드 실패"
        assert quant_config is not None, "✗ Quantization config 로드 실패"
        print(f"✓ 로드된 config: {quant_config}")
        
        bitlinear_count = count_bitlinear_layers(loaded_model)
        print(f"✓ BitLinear 레이어: {bitlinear_count}개")
        assert bitlinear_count > 0, "✗ BitLinear 레이어가 없습니다"
        
        # 6. Forward pass 테스트
        print("5. Forward pass 테스트...")
        input_ids = torch.randint(0, 1000, (1, 8))
        with torch.no_grad():
            output = loaded_model(input_ids=input_ids, decoder_input_ids=input_ids)
        print(f"✓ Forward pass 성공! (출력 shape: {output.logits.shape})")
    
    print("\n" + "=" * 60)
    print("테스트 5 완료: PyTorch 저장/로드 통과 ✓")
    print("=" * 60)


def main():
    """모든 테스트 실행"""
    print("\n" + "=" * 60)
    print("Quantization Config 저장/로드 기능 통합 테스트")
    print("=" * 60 + "\n")
    
    try:
        # 테스트 1: 기본 저장/로드
        test_save_and_load_config()
        
        # 테스트 2: 파일이 없을 때
        test_load_nonexistent_config()
        
        # 테스트 3: 실제 quantization 적용
        test_quantization_with_saved_config()
        
        # 테스트 4: 통합 시나리오
        test_integration_scenario()
        
        # 테스트 5: PyTorch 저장/로드
        test_pytorch_save_load()
        
        # 최종 결과
        print("\n" + "=" * 60)
        print("✅ 모든 테스트 통과!")
        print("Quantization 설정 저장/로드 기능이 정상 동작합니다.")
        print("=" * 60 + "\n")
        
        return 0
        
    except AssertionError as e:
        print("\n" + "=" * 60)
        print("❌ 테스트 실패")
        print("=" * 60)
        print(f"\n오류: {e}\n")
        return 1
    
    except Exception as e:
        print("\n" + "=" * 60)
        print("❌ 예상치 못한 오류")
        print("=" * 60)
        print(f"\n오류: {e}\n")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
