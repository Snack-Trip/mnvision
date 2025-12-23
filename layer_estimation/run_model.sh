#!/usr/bin/env bash
set -euo pipefail

# ======= 입력/출력 =======
DISP="disparity_map/2x3x3_one_frame_00073_disp.npy"   # 입력 시차맵(.npy)
BBOX="bbox/2x3x3_one_frame_00073.npy"
WORK_DIR="work"                          # 산출물 저장 루트

# ======= 카메라 파라미터 =======
FX=1033          # focal length [px] (수정 필요)
BASELINE=0.06    # baseline [m]

# ======= 층수 파라미터 =======
Z_FRONT=1.50     # 0층 기준 깊이 [m]
SPACING=0.15     # 층 간 간격 [m]
TOL_M=0.05       # 허용 오차 [m]
MIN_LAYER=1
MAX_LAYER=3
METHOD="median"  # median | center

python model_ssong.py run_layers_from_arrays \
  --disp "$DISP" \
  --bbox "$BBOX" \
  --fx "$FX" \
  --baseline "$BASELINE" \
  --z_front "$Z_FRONT" \
  --spacing "$SPACING" \
  --tol_m "$TOL_M" \
  --min_layer "$MIN_LAYER" \
  --max_layer "$MAX_LAYER" \
  --method "$METHOD" \
  --work_dir "$WORK_DIR"
