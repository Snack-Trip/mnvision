#!/usr/bin/env bash
set -euo pipefail

# 프로젝트 루트 (이 스크립트가 layer_inference/ 아래에 있을 때)
ROOT_DIR="$(cd "$(dirname "$0")"/.. && pwd)"

# ===== 입력 =====
LEFT_IMG="3x3x3_random_frame_00000.png" 

# stem 추출 (파일명에서 확장자 제거)
STEM="$(basename "$LEFT_IMG")"
STEM="${STEM%.*}"

# 산출물 / 입력 경로들
BBOX_PATH="bbox/${STEM}.npy"
LAYER_JSON="work/layer_out/${STEM}_depth.json"
VIZ_DIR="work/viz"
OUT_IMG="$VIZ_DIR/${STEM}_viz.png"

# ===== 경로 검증 =====
if [[ ! -f "$LEFT_IMG" ]]; then
  echo "❌ LEFT_IMG not found: $LEFT_IMG" >&2; exit 1
fi
if [[ ! -f "$BBOX_PATH" ]]; then
  echo "❌ BBOX_PATH not found: $BBOX_PATH" >&2; exit 1
fi
if [[ ! -f "$LAYER_JSON" ]]; then
  echo "❌ LAYER_JSON not found: $LAYER_JSON" >&2; exit 1
fi
mkdir -p "$VIZ_DIR"

export LEFT_IMG BBOX_PATH LAYER_JSON OUT_IMG

# ===== 실행 =====
python3 - <<'PY'
import os
import numpy as np
from pathlib import Path
from visualization import draw_layers_on_image

left_img   = os.environ["LEFT_IMG"]
bbox_path  = os.environ["BBOX_PATH"]     # 경로 그대로 전달 (사전 np.load 안함)
layer_json = os.environ["LAYER_JSON"]
out_img    = os.environ["OUT_IMG"]

bbox_array = np.load(bbox_path)

draw_layers_on_image(
    image_path=left_img,
    bbox_array=bbox_array,  
    layer_json=layer_json,
    output_path=out_img
)


print(f"✅ saved → {out_img}")
PY
