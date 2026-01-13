# Checkpoint Validation Tests

이 디렉토리는 학습된 체크포인트의 타입과 가중치 분포를 검증하기 위한 테스트 도구들을 포함합니다.

## 테스트 파일 개요

### 1. `test_checkpoint_checker.py`
체크포인트의 구조, 설정, 파라미터 dtype, 가중치 분포를 종합적으로 분석합니다.

**기능:**
- 체크포인트 디렉토리의 파일 목록 확인
- 모델 파라미터의 dtype 통계
- 가중치의 분포 및 고유값 분석

**사용 방법:**
```bash
python test_checkpoint_checker.py
```

출력 결과는 `checkpoint_analysis_result.txt`에 저장됩니다.

**체크포인트 경로 변경:**
```python
# 파일 내 하드코딩으로 checkpoint_path 변수 수정
checkpoint_path = "/path/to/your/checkpoint"
```

**특정 레이어 분석:**
```python
# analyze_weight_distribution 함수의 layer_name 파라미터 지정
analyze_weight_distribution(
    checkpoint_path, 
    layer_name="encoder.block.0.layer.1.DenseReluDense.wi.weight"
)
```

---

### 2. `test_checkpoint_caster.py`
가중치를 int8로 캐스팅하는 여러 방법을 비교하여 양자화 전후의 통계를 분석합니다.

**기능:**
- 원본 가중치 통계 (dtype, shape, min/max, mean/std)
- 단순 int8 캐스팅 결과
- BitNet 스타일 스케일링 후 int8 캐스팅 결과

**사용 방법:**
```bash
# 기본 실행
python test_checkpoint_caster.py

# 환경변수로 설정 변경 혹은 하드코딩으로 지정
# export CHECKPOINT_PATH="/path/to/checkpoint"
# export LAYER_NAME="encoder.block.0.layer.1.DenseReluDense.wi.weight"
# export CAST_ANALYSIS_OUT="my_analysis.txt"
python test_checkpoint_caster.py
```

**출력 파일:** `checkpoint_cast_analysis.txt` (또는 `CAST_ANALYSIS_OUT` 환경변수로 지정)

**분석 결과 예시:**
```
[original (as loaded)]
  dtype        : torch.float32
  shape        : [2048, 512]
  unique_count : 524288
  min / max    : -0.123456 / 0.234567

[naive int8 cast]
  dtype        : torch.int8
  unique_count : 1  
  unique_vals  : [0]  # 손실!

[scaled int8 (abs-mean)]
  dtype        : torch.int8
  unique_count : 3
  unique_vals  : [-1, 0, 1]  # 올바른 양자화
```

---

### 3. `test_model_cast.py`
전체 모델을 BitNet CUDA 커널 호환 포맷으로 양자화 및 패킹합니다.

**기능:**
- Abs-mean 스케일링을 사용한 [-1, 0, 1] 양자화
- WMMA 타일(16x32) 기반 2bit 패킹
- 스케일 팩터 저장
- 조건 미충족 레이어는 FP16으로 유지

**사용 방법:**
```bash
python test_model_cast.py
```

**체크포인트 경로 변경:**
```python
# main() 함수 내 checkpoint 변수 수정
checkpoint = "/path/to/your/checkpoint"
save_path = "packed_model.pt"
```

**출력 파일:** `packed_model.pt`
```python
{
    "state_dict_packed": {
        # 패킹된 가중치 (int8, 2bit 압축)
        # 또는 FP16 파라미터
    },
    "layer_scales": {
        # 각 레이어의 스케일 팩터
    }
}
```

**패킹 조건:**
- 가중치 차원: `N % 16 == 0` 및 `K % 32 == 0`
- 조건 미충족 시 FP16으로 스킵되며 출력에 표시됨

---