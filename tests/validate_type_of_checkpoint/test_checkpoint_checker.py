import os
import json
import sys
import torch
from transformers import AutoModelForSeq2SeqLM, AutoConfig

def check_checkpoint_info(checkpoint_path):
    """
    체크포인트 경로의 모델 타입 및 양자화 정보를 확인합니다.
    """
    print(f"\n{'='*80}")
    print(f"Checkpoint Path: {checkpoint_path}")
    print(f"{'='*80}\n")
    
    # 1. 디렉토리 내 파일 목록 확인
    print("📁 Files in checkpoint directory:")
    if os.path.exists(checkpoint_path):
        files = os.listdir(checkpoint_path)
        for f in sorted(files):
            file_path = os.path.join(checkpoint_path, f)
            if os.path.isfile(file_path):
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                print(f"  - {f:40s} ({size_mb:.2f} MB)")
            else:
                print(f"  - {f:40s} (directory)")
    else:
        print(f"  ❌ Path does not exist!")
        return
    
    # 2. config.json 확인
    print("\n📄 config.json:")
    config_path = os.path.join(checkpoint_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"  - model_type: {config.get('model_type', 'N/A')}")
        print(f"  - dtype: {config.get('dtype', 'N/A')}")
        print(f"  - architectures: {config.get('architectures', 'N/A')}")
        print(f"  - d_model: {config.get('d_model', 'N/A')}")
        print(f"  - num_layers: {config.get('num_layers', 'N/A')}")
    else:
        print("  ❌ config.json not found")
    
    # 3. quantization_config.json 확인
    print("\n🔧 quantization_config.json:")
    quant_config_path = os.path.join(checkpoint_path, "quantization_config.json")
    if os.path.exists(quant_config_path):
        with open(quant_config_path, 'r') as f:
            quant_config = json.load(f)
        print(f"  - use_quantization: {quant_config.get('use_quantization', 'N/A')}")
        print(f"  - quantization_target: {quant_config.get('quantization_target', 'N/A')}")
        print(f"  - bitlinear_version: {quant_config.get('bitlinear_version', 'N/A')}")
    else:
        print("  ⚠️  quantization_config.json not found (no quantization or old format)")
    
    # 4. 모델 파일 확인
    print("\n💾 Model files:")
    model_files = [
        'pytorch_model.bin',
        'model.safetensors', 
        'pytorch_model_quantized.pt',
        'pytorch_model-00001-of-00001.bin'
    ]
    for model_file in model_files:
        model_path = os.path.join(checkpoint_path, model_file)
        if os.path.exists(model_path):
            size_mb = os.path.getsize(model_path) / (1024 * 1024)
            print(f"  ✓ {model_file:40s} ({size_mb:.2f} MB)")
        else:
            print(f"  ✗ {model_file:40s} (not found)")
    
    # 5. 실제 모델 로드하여 파라미터 dtype 확인
    print("\n🔍 Loading model to check actual parameter dtypes...")
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_path)
        
        # 첫 10개 파라미터의 dtype 확인
        print("\n  Sample parameter dtypes:")
        param_count = 0
        dtype_counts = {}
        
        for name, param in model.named_parameters():
            dtype_str = str(param.dtype)
            dtype_counts[dtype_str] = dtype_counts.get(dtype_str, 0) + 1
            
            if param_count < 10:
                print(f"    {name:60s} {param.dtype} {list(param.shape)}")
                param_count += 1
        
        print(f"\n  Parameter dtype summary:")
        total_params = sum(dtype_counts.values())
        for dtype_str, count in sorted(dtype_counts.items()):
            percentage = (count / total_params) * 100
            print(f"    {dtype_str:20s}: {count:5d} layers ({percentage:.1f}%)")
        
        # 총 파라미터 수 및 메모리 사용량
        total_params = sum(p.numel() for p in model.parameters())
        total_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
        print(f"\n  Total parameters: {total_params:,}")
        print(f"  Estimated memory: {total_size_mb:.2f} MB")
        
    except Exception as e:
        print(f"  ❌ Failed to load model: {e}")
    
    print(f"\n{'='*80}\n")

def analyze_weight_distribution(checkpoint_path, layer_name=None, show_top_n=5):
    """
    가중치 분포를 분석합니다.
    
    Args:
        checkpoint_path: 체크포인트 경로
        layer_name: 특정 레이어 이름 (None이면 첫 번째 Linear 레이어들 분석)
        show_top_n: 분석할 레이어 개수
    """
    print(f"\n📊 Weight Distribution Analysis:")
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_path)
        state_dict = model.state_dict()
        
        if layer_name:
            # 특정 레이어 분석
            if layer_name not in state_dict:
                print(f"  ❌ Layer '{layer_name}' not found.")
                print(f"  Available layers (first 10):")
                for i, key in enumerate(list(state_dict.keys())[:10]):
                    print(f"    - {key}")
                return
            
            weights = state_dict[layer_name]
            unique_vals = torch.unique(weights)
            print(f"\n  Layer: {layer_name}")
            print(f"    - Shape: {list(weights.shape)}")
            print(f"    - dtype: {weights.dtype}")
            print(f"    - Unique values: {len(unique_vals)}")
            if len(unique_vals) <= 10:
                print(f"    - Values: {unique_vals.tolist()}")
            else:
                print(f"    - Min: {weights.min().item():.6f}, Max: {weights.max().item():.6f}")
                print(f"    - Mean: {weights.float().mean().item():.6f}, Std: {weights.float().std().item():.6f}")
        else:
            # 여러 Linear 레이어 분석
            print(f"\n  Analyzing top {show_top_n} weight layers:")
            count = 0
            for name, param in state_dict.items():
                if 'weight' in name and len(param.shape) >= 2 and count < show_top_n:
                    unique_vals = torch.unique(param)
                    print(f"\n  [{count+1}] {name}")
                    print(f"    - Shape: {list(param.shape)}")
                    print(f"    - dtype: {param.dtype}")
                    print(f"    - Unique values: {len(unique_vals)}")
                    if len(unique_vals) <= 10:
                        print(f"    - Values: {unique_vals.tolist()}")
                    else:
                        print(f"    - Min: {param.min().item():.6f}, Max: {param.max().item():.6f}")
                        print(f"    - Mean: {param.float().mean().item():.6f}, Std: {param.float().std().item():.6f}")
                    count += 1
                    
    except Exception as e:
        print(f"  ❌ Failed to analyze weights: {e}")

if __name__ == "__main__":
    checkpoint_path = "/home/isl_hjlim/workspace2025/BitTP/checkpoint/results/eth(128)/t5-small-both-eth-pixel_20251110_044201"
    
    # 출력을 파일로 저장
    output_file = "checkpoint_analysis_result.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        # stdout을 파일로 리디렉션
        original_stdout = sys.stdout
        sys.stdout = f
        
        try:
            check_checkpoint_info(checkpoint_path)
            analyze_weight_distribution(checkpoint_path, layer_name=None, show_top_n=131)
        finally:
            # stdout 복원
            sys.stdout = original_stdout
    
    print(f"✅ Analysis results saved to: {output_file}")