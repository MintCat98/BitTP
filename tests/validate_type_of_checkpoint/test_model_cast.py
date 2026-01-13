import torch
from pathlib import Path
import sys
from transformers import AutoModelForSeq2SeqLM

# BitNet CUDA 커널이 기대하는 패킹 포맷을 그대로 사용하기 위해 기존 pack_weight 유틸을 재사용
ROOT = Path(__file__).resolve().parents[1]
PACK_UTIL_PATH = ROOT / "test_bitnet_kernel"
sys.path.append(str(PACK_UTIL_PATH))
from test_bitnet_kernel.pack_weight import convert_weight_int8_to_int2  # noqa: E402


def quantize_and_pack_bitnet_style(w):
    """Abs-mean 스케일링 후 [-1,0,1]로 양자화하고, 커널 호환 2bit 패킹.

    패킹 로직은 pack_weight.convert_weight_int8_to_int2와 동일하며,
    커널의 decode_i2s_to_i8s(값-2 복원) 흐름에 맞춰 +2 시프트 후 2bit 압축된다.
    """
    scale = 1.0 / w.abs().mean().clamp(min=1e-5)
    w_quant = (w * scale).round().clamp(-1, 1).to(torch.int8)
    # convert_weight_int8_to_int2 내부에서 +2 시프트 후 WMMA용 permutation 및 2bit 압축/인터리브 수행
    w_packed = convert_weight_int8_to_int2(w_quant)
    return w_packed.to(torch.int8), scale

# 실제 모델 전체에 적용하는 루프
def process_model_for_kernel(state_dict):
    new_state_dict = {}
    layer_scales = {}
    skipped = []
    
    for name, param in state_dict.items():
        if "weight" in name and param.dim() == 2:
            N, K = param.shape
            # pack_weight는 N%16==0, K%32==0 전제를 가짐 (wmma 16x32 타일)
            if (N % 16 == 0) and (K % 32 == 0):
                packed_w, scale = quantize_and_pack_bitnet_style(param.data)
                new_state_dict[name] = packed_w
                layer_scales[name] = scale
            else:
                skipped.append((name, list(param.shape)))
                new_state_dict[name] = param.to(torch.float16)
        else:
            # 가중치 외 (Bias 등)는 FP16으로 최소화
            new_state_dict[name] = param.to(torch.float16)
            
    return new_state_dict, layer_scales, skipped


def main():
    checkpoint = "/home/isl_hjlim/workspace2025/BitTP/checkpoint/results/eth(128)/t5-small-both-eth-pixel_20251110_044201"
    save_path = "packed_model.pt"

    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)
    new_sd, scales, skipped = process_model_for_kernel(model.state_dict())

    # 패킹된 weight + 축소된 bias 등을 저장
    torch.save({
        "state_dict_packed": new_sd,
        "layer_scales": scales,
    }, save_path)

    print(f"saved packed checkpoint -> {save_path}")
    if skipped:
        print("skipped (kept fp16):")
        for name, shape in skipped:
            print(f"  - {name}: {shape}")


if __name__ == "__main__":
    main()