# model.py
"""
Pipeline:
  1) convert     : disparity(.npy) -> depth(.npy)
  2) match-bbox  : depth + bbox(.npy) -> per-object depth crops(.npy)
  3) match-layer : per-object depth -> layer JSON

추가: 'pipeline' 서브커맨드로 1~3 단계를 한 번에 수행.
"""

import os
import re
import json
import argparse
import numpy as np
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
from types import SimpleNamespace

import matplotlib.pyplot as plt
SAVE_DIR = "/abr/coss32/workspace/result/temp"
os.makedirs(SAVE_DIR, exist_ok=True)

# =========================
# (1) disparity -> depth
# =========================
@dataclass
class CameraParams:
    focal_length_px: float  # fx [px]
    baseline_m: float       # baseline [m]

def disparity_to_depth(disparity: np.ndarray,
                       cam: CameraParams,
                       min_disp: float = 0.1,
                       max_disp: float = 512.0) -> np.ndarray:
    d = disparity.astype(np.float32)
    fx, B = cam.focal_length_px, cam.baseline_m
    valid = np.isfinite(d) & (d > min_disp) & (d < max_disp)
    Z = np.full_like(d, np.nan, dtype=np.float32)
    Z[valid] = (fx * B) / d[valid]
    return Z

# =========================
# (2) depth + bbox -> crops
# =========================
def clamp_box(x1, y1, x2, y2, W, H) -> Tuple[int, int, int, int]:
    x1 = max(0, min(W - 1, int(round(x1))))
    y1 = max(0, min(H - 1, int(round(y1))))
    x2 = max(0, min(W - 1, int(round(x2))))
    y2 = max(0, min(H - 1, int(round(y2))))
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return x1, y1, x2, y2

# =========================
# (3) crops -> layer
# =========================
def repr_depth(crop: np.ndarray, method: str) -> float:
    """
    method:
      - "median": 유효 픽셀의 중앙값
      - "center": 크롭 중심 픽셀의 값(유효값이 아니면 중심 부근에서 가장 가까운 유효값 탐색)
    """
    if crop.size == 0:
        return float("nan")

    valid_mask = np.isfinite(crop) & (crop > 0)

    if method == "center":
        h, w = crop.shape[:2]
        cy, cx = h // 2, w // 2

        # 1) 중심 픽셀이 유효하면 바로 반환
        if 0 <= cy < h and 0 <= cx < w and valid_mask[cy, cx]:
            return float(crop[cy, cx])

        # 2) 중심 주변에서 최근접 유효값 탐색 (점진적 반경 확장)
        max_radius = max(h, w)
        for r in range(1, max_radius + 1):
            y1, y2 = max(0, cy - r), min(h - 1, cy + r)
            x1, x2 = max(0, cx - r), min(w - 1, cx + r)

            # 가장자리를 따라 유효 픽셀만 검사 (사각 링)
            # 상/하 행
            for x in range(x1, x2 + 1):
                if valid_mask[y1, x]:
                    return float(crop[y1, x])
                if valid_mask[y2, x]:
                    return float(crop[y2, x])
            # 좌/우 열
            for y in range(y1 + 1, y2):  # 모서리는 중복이니 제외
                if valid_mask[y, x1]:
                    return float(crop[y, x1])
                if valid_mask[y, x2]:
                    return float(crop[y, x2])

        # 3) 끝까지 못 찾으면 NaN
        return float("nan")

    vals = crop[valid_mask]
    if vals.size == 0:
        return float("nan")
    return float(np.median(vals))

def snap_layer(z_obj: float, Z_front: float, spacing: float,
               min_layer: int, max_layer: int, tol_m: float) -> Tuple[int, float, float, bool]:
    """
    Z_k = Z_front - k*spacing (k=min_layer..max_layer)
    """
    if not np.isfinite(z_obj):
        k = min_layer
        z_near = Z_front - k * spacing
        return k, float(z_near), float("nan"), False

    k_star = (Z_front - z_obj) / spacing
    k = int(np.round(k_star))
    k = max(min_layer, min(max_layer, k))
    z_near = Z_front - k * spacing
    abs_err = abs(z_obj - z_near)
    within = abs_err <= tol_m
    return k, float(z_near), float(abs_err), bool(within)

# =========================
# pipeline 함수
# =========================
def run_layers_from_arrays(
    disp_array: np.ndarray,
    bbox_array: np.ndarray,
    fx: float,
    baseline: float,
    z_front: float,
    spacing: float,
    tol_m: float,
    min_layer: int,
    max_layer: int,
    method: str,
) -> List[dict]:
    """
    Args:
        disp_array : np.ndarray, 시차 맵 배열
        bbox_array : np.ndarray, bbox 배열
        fx : float, focal length [px]
        baseline : float, baseline [m]
        z_front : float, 카메라의 높이 (팔레트 제외) [m]
        spacing : float, 박스 높이 (층 높이) [m]
        tol_m : float, 오차 허용 범위 [m]
        min_layer : int, 최소 층
        max_layer : int, 최대 층
        method : str, 대푯값 산출 방식 ("median" or "center")

    Returns:
        List[dict]: 객체별 층수 추론 결과 리스트
    """
    # 1) disparity -> depth (배열)
    cam = CameraParams(focal_length_px=fx, baseline_m=baseline)
    depth = disparity_to_depth(disp_array, cam)

    # 2) depth + bbox -> crops (배열)
    H, W = depth.shape

    crops = [] 
    for i, row in enumerate(bbox_array):
        x1, y1, x2, y2 = row[:4]
        grid_x = int(row[4]) if bbox_array.shape[1] >= 6 else None
        grid_y = int(row[5]) if bbox_array.shape[1] >= 6 else None
        obj_id = int(row[6]) if bbox_array.shape[1] >= 7 else (i + 1)
        x1c, y1c, x2c, y2c = clamp_box(x1, y1, x2, y2, W, H)
        crop = depth[y1c:y2c+1, x1c:x2c+1]

        crops.append((obj_id, grid_x, grid_y, crop))
        
        # ======================
        # ✅ crop depth 분포 히스토그램 저장
        # ======================
        valid_depths = crop[np.isfinite(crop) & (crop > 0)]
        if valid_depths.size > 0:
            plt.figure(figsize=(5, 3))
            plt.hist(valid_depths, bins=50, color='steelblue', alpha=0.7)
            plt.title(f"Obj {obj_id} Depth Distribution")
            plt.xlabel("Depth (m)")
            plt.ylabel("Frequency")
            plt.grid(alpha=0.3)

            save_path = os.path.join(SAVE_DIR, f"obj_{obj_id:02d}_hist.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            print(f"[obj {obj_id}] 유효한 depth 값이 없습니다.")

    # 3) crops -> layer
    pair_results = []
    for obj_id, grid_x, grid_y, crop in sorted(crops, key=lambda t: t[0]):
        if method in ["median", "center"]:
            z = repr_depth(crop, method)
            layer, z_near, err, within = snap_layer(z, z_front, spacing, min_layer, max_layer, tol_m)
        elif method == "distribution":
            valid_depths = crop[np.isfinite(crop) & (crop > 0)]

            k_cont = (z_front - valid_depths) / spacing  # 실수형
            k_round = np.round(k_cont).astype(int)

            # 범위 제한
            k_round = np.clip(k_round, min_layer, max_layer)

            # bincount을 위해 0-based로 offset 적용
            offset = min_layer
            num_bins = max_layer - min_layer + 1
            counts = np.bincount(k_round - offset, minlength=num_bins)

            total = counts.sum()
            if total == 0:
                # 이상 케이스: 모든 픽이 범위 밖이었다면 fallback
                z = float(np.median(valid_depths))
                layer, z_near, err, within = snap_layer(z, z_front, spacing, min_layer, max_layer, tol_m)
            else:
                idx_max = int(np.argmax(counts))   # 0-based
                k_star = offset + idx_max          # 실제 층 번호

                ratio = float(counts[idx_max]) / float(total)

                # 선택된 층에 속한 픽들만 골라 대표 깊이 계산
                mask = (k_round == k_star)
                if np.any(mask):
                    z_selected = float(np.median(valid_depths[mask]))
                else:
                    z_selected = float(np.median(valid_depths))

                z = z_selected
                layer = int(k_star)
                z_near = z_front - layer * spacing
                err = abs(z - z_near)
                within = err <= tol_m

            # # 각 픽셀의 예상 층 번호 계산
            # k_star = (z_front - valid_depths) / spacing
            # k_rounded = np.round(k_star).astype(int)

            # # 범위 제한
            # k_rounded = np.clip(k_rounded, min_layer, max_layer)

            # # 각 층별 비율 계산
            # unique, counts = np.unique(k_rounded, return_counts=True)
            # total = counts.sum()
            # ratios = counts / total

            # # 가장 많이 포함된 층 선택
            # best_idx = np.argmax(ratios)
            # layer = int(unique[best_idx])
            # ratio = float(ratios[best_idx])

            # # 대표 깊이 = 해당 층 평균 깊이로 설정
            # layer_mask = k_rounded == layer
            # z = np.median(valid_depths[layer_mask]) if np.any(layer_mask) else np.median(valid_depths)

            # # 층 중앙 깊이 계산 및 오차
            # z_near = z_front - layer * spacing
            # err = abs(z - z_near)
            # within = err <= tol_m

        else:
            raise ValueError(f"Unknown method: {method}")
        
        pair_results.append({
            "obj_id": obj_id,
            "grid_x": grid_x,
            "grid_y": grid_y,
            "depth_m": None if not np.isfinite(z) else (z_front - z),
            "nearest_layer_depth_m": None if not np.isfinite(z_near) else float(z_front - z_near),
            "abs_error_m": None if not np.isfinite(err) else float(err),
            "within_tolerance": bool(within),
            "layer": int(layer)
        })

    # print('pair_results: ', pair_results)

    return pair_results


# =========================
# 호출용 함수
# =========================
def layer_estimation(args, disparity_map_npy, bbox_npy):
    """
    inference.py에서 호출되는 메인 함수

    Args:
        args : 아래 파라미터
        disparity_map_npy : np.ndarray, 시차 맵 배열
        bbox_npy : np.ndarray, bbox 배열

    Returns:
        pair_results : List[dict], 객체별 층수 추론 결과 리스트
        total_time : float, 소요 시간 (초)
    """
    detect_start = time.time()
    
    # 기본 파라미터 설정
    FX = getattr(args, "fx", 1033)                  # focal length [px] 기존 1033 / calibration 1391
    BASELINE = getattr(args, "baseline", 0.06)      # baseline [m]
    Z_FRONT = getattr(args, "z_front", 1.50)        # 카메라의 높이 (팔레트 제외) [m]
    SPACING = getattr(args, "spacing", 0.15)        # 박스 높이 (층 높이) [m]
    TOL_M = getattr(args, "tol_m", SPACING * 0.5)   # 오차 허용 범위 [m]
    MIN_LAYER = getattr(args, "min_layer", 1)       # 최소 층
    MAX_LAYER = getattr(args, "max_layer", 3)       # 최대 층
    METHOD = getattr(args, "method", "center")      # 대푯값 산출 방식 (현재는 numpy 배열의 median 값을 사용중)

    pair_results = run_layers_from_arrays(
        disp_array=disparity_map_npy,
        bbox_array=bbox_npy,
        fx=FX,
        baseline=BASELINE,
        z_front=Z_FRONT,
        spacing=SPACING,
        tol_m=TOL_M,
        min_layer=MIN_LAYER,
        max_layer=MAX_LAYER,
        method=METHOD,
    )

    detect_end = time.time()
    total_time = detect_end - detect_start

    return pair_results, total_time

# =========================
# 유닛 테스트용 함수
# =========================
def layer_estimation_from_paths(
    disp_path: str,
    bbox_path: str,
    fx: float = 1033.0,
    baseline: float = 0.06,
    z_front: float = 1.5,
    spacing: float = 0.15,
    tol_m: float = 0.05,
    min_layer: int = 1,
    max_layer: int = 3,
    method: str = "center"
):
    """파일 경로 입력 버전 — .npy를 로드하고 layer_estimation() 호출"""
    print(f"[INFO] Loading disparity map: {disp_path}")
    disparity_map_npy = np.load(disp_path)
    
    print(f"[INFO] Loading bbox array: {bbox_path}")
    bbox_npy = np.load(bbox_path)

    # args를 SimpleNamespace로 만들어 getattr로 접근 가능하게
    args = SimpleNamespace(
        fx=fx,
        baseline=baseline,
        z_front=z_front,
        spacing=spacing,
        tol_m=tol_m,
        min_layer=min_layer,
        max_layer=max_layer,
        method=method,
    )

    results, elapsed = layer_estimation(args, disparity_map_npy, bbox_npy)

    print(f"[DONE] Processing complete in {elapsed:.3f}s")
    return results