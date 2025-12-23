import os
import re
import json
from pathlib import Path
from typing import Optional, Union
import cv2
import numpy as np


# ===============================
# 내부 유틸
# ===============================
def _extract_obj_id_from_path(npy_path: Union[str, Path]) -> Optional[int]:
    m = re.search(r"obj_(\d+)\.npy$", str(npy_path))
    return int(m.group(1)) if m else None


def load_layers_map(layer_json: Union[str, Path]) -> dict:
    """layer_out/*.json -> {obj_id: layer} 매핑"""
    layer_json = Path(layer_json)
    with layer_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    id2layer = {}
    for item in data.get("results", []):
        obj_path = item.get("obj_npy", "")
        obj_id = _extract_obj_id_from_path(obj_path)
        if obj_id is not None:
            id2layer[obj_id] = int(item.get("layer", 0))
    return id2layer


# ===============================
# 시각화 메인 함수
# ===============================
def draw_layers_on_image(
    image_path: Union[str, Path],
    bbox_array: np.ndarray,
    layer_json: Union[dict, list],
    output_path: Union[str, Path],
) -> None:
    """
    원본 이미지 위에 bbox + 층수 라벨(L:K) + 깊이(h:값[m])을 그려서 output_path로 저장.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {image_path}")

    boxes = np.asarray(bbox_array)
    if boxes.ndim != 2 or boxes.shape[1] < 4:
        raise ValueError(f"bbox shape invalid: {boxes.shape}")

    if isinstance(layer_json, dict):
        records = layer_json.get("results", [])
    elif isinstance(layer_json, list):
        records = layer_json
    else:
        records = []

    id2info = {}  # obj_id -> (layer, depth_m)
    for rec in records:
        obj_id = rec.get("obj_id")
        if obj_id is None:
            continue
        layer = rec.get("layer")
        depth_m = rec.get("depth_m")
        if isinstance(depth_m, float) and not np.isfinite(depth_m):
            depth_m = None
        id2info[int(obj_id)] = (layer, depth_m)

    H, W = img.shape[:2]
    bbox_color = (0, 200, 0)
    text_color = (255, 255, 255)
    fill_color = (0, 180, 0)
    font_scale = 0.8
    thickness = 2

    for i, row in enumerate(boxes):
        x1, y1, x2, y2 = map(int, row[:4])
        obj_id = int(row[6]) if boxes.shape[1] >= 7 else (i + 1)
        layer, depth_m = id2info.get(obj_id, (None, None))

        # 좌표 보정
        x1 = max(0, min(W - 1, x1))
        y1 = max(0, min(H - 1, y1))
        x2 = max(0, min(W - 1, x2))
        y2 = max(0, min(H - 1, y2))
        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1

        # 라벨 문자열 (깊이 있으면 h: 표기)
        if depth_m is not None:
            label = f"id:{obj_id}  L:{'?' if layer is None else layer}  h:{depth_m:.2f}m"
        else:
            label = f"id:{obj_id}  L:{'?' if layer is None else layer}"

        # 그리기
        cv2.rectangle(img, (x1, y1), (x2, y2), bbox_color, thickness)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        tx1, ty1 = x1, y1 - th - base - 8
        if ty1 < 0:
            ty1 = y1 + thickness + 2
        tx2, ty2 = tx1 + tw + 10, ty1 + th + 6

        cv2.rectangle(img, (tx1, ty1), (tx2, ty2), fill_color, -1)
        cv2.putText(
            img, label, (tx1 + 5, ty1 + th + 1),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)

# ===============================
# inference.py 호출용 통합 함수
# ===============================
def visualize_layer_result(args, bbox_npy, layer_json, output_dir, run_name):
    """
    inference.py에서 호출되는 시각화 통합 함수.
    - 이미지 경로: args.left_imgs
    - bbox_npy: np.ndarray 또는 .npy 경로
    - layer_json: layer_inference() 결과(JSON 경로)
    - output_dir, run_name: 결과 저장용 디렉토리 및 이름
    """
    # bbox 로드
    if isinstance(bbox_npy, (str, os.PathLike)):
        bbox_arr = np.load(bbox_npy)
    else:
        bbox_arr = bbox_npy

    # layer_json 저장
    layer_out_dir = os.path.join(output_dir, run_name, "layer_out")
    Path(layer_out_dir).mkdir(parents=True, exist_ok=True)
    layer_json_path = os.path.join(layer_out_dir, "layers.json")

    if isinstance(layer_json, (dict, list)):
        with open(layer_json_path, "w", encoding="utf-8") as f:
            json.dump(layer_json, f, ensure_ascii=False, indent=2)
        print(f"[INFO] layer_json saved → {layer_json_path}")
        layer_json_input = layer_json  # draw 함수에 바로 넘겨도 되고
    elif isinstance(layer_json, (str, os.PathLike)):
        layer_json_input = layer_json
    else:
        raise TypeError(f"Invalid layer_json type: {type(layer_json)}")

    # 결과 이미지 경로 생성
    final_img_path = os.path.join(output_dir, run_name, "viz", f"{Path(args.left_imgs).stem}_viz.png")

    # 시각화 실행
    draw_layers_on_image(
        image_path=args.left_imgs,
        bbox_array=bbox_arr,
        layer_json=layer_json,
        output_path=final_img_path,
    )

    return final_img_path
