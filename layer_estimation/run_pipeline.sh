#!/usr/bin/env bash
set -euo pipefail

# ======================================
# run_pipeline.sh
# 1) disparity(.npy) + bbox(.npy)로 층수 추론
# 2) 결과 JSON 및 시각화 이미지 생성
# ======================================

DISP="disparity_map/3x3x3_random_frame_00000.npy"   # 입력 시차맵(.npy)
BBOX="bbox/3x3x3_random_frame_00000.npy"            # 입력 bbox(.npy)
IMAGE="images/3x3x3_random_frame_00000.png"         # 원본 이미지(.png or .jpg)
WORK_DIR="result"                                   # 산출물 저장 루트
RUN_NAME="test_004_distribution"                    # 실험 이름

# ======= 카메라 파라미터 =======
FX=1033          # focal length [px]
BASELINE=0.06    # baseline [m]

# ======= 층수 파라미터 =======
Z_FRONT=1.50     # 카메라 기준 높이 [m]
SPACING=0.15     # 층 간 간격 [m]
TOL_M=0.075      # 허용 오차 [m]
MIN_LAYER=1
MAX_LAYER=3
METHOD="distribution"   # center | median | distribution

GT="gt/3x3x3_random_frame_00000.txt"  # (옵션) 층수 정답 파일 경로

# ======= 실행 =======
echo ">>> Running pipeline..."
python pipeline.py \
  --disp "$DISP" \
  --bbox "$BBOX" \
  --image "$IMAGE" \
  --output_dir "$WORK_DIR" \
  --run_name "$RUN_NAME" \
  --fx "$FX" \
  --baseline "$BASELINE" \
  --z_front "$Z_FRONT" \
  --spacing "$SPACING" \
  --tol_m "$TOL_M" \
  --min_layer "$MIN_LAYER" \
  --max_layer "$MAX_LAYER" \
  --method "$METHOD" \
  --gt "$GT"