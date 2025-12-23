import os
import json
import time
from types import SimpleNamespace
from pathlib import Path
import numpy as np

from model import  layer_estimation_from_paths
from visualization import visualize_layer_result
from height_hist import compute_floor_ratios, save_floor_ratios_report

def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def run_pipeline(
    disp_path: str,
    bbox_path: str,
    image_path: str,
    output_dir: str,
    run_name: str,
    fx: float,
    baseline: float,
    z_front: float,
    spacing: float,
    tol_m: float,
    min_layer: int,
    max_layer: int,
    method: str,   # "center" | "median" | "distribution"(옵션)
    gt_path: str,
):
    """
    1) disparity(.npy)+bbox(.npy)로 층수 추론
    2) 결과 JSON 저장: {output_dir}/{run_name}/layer_out/layers.json
    3) 원본 이미지에 bbox+층수/깊이 라벨 오버레이 저장: {output_dir}/{run_name}/viz/{image_stem}_viz.png
    4) (옵션) GT가 주어지면 층수 정답/오답 비율 계산 및 리포트 저장: {output_dir}/{run_name}/metrics/
    """
    t0 = time.time()

    # 1) 층수 추론 실행 (model.layer_estimation_from_paths)
    results = layer_estimation_from_paths(
        disp_path=disp_path,
        bbox_path=bbox_path,
        fx=fx,
        baseline=baseline,
        z_front=z_front,
        spacing=spacing,
        tol_m=tol_m,
        min_layer=min_layer,
        max_layer=max_layer,
        method=method,
    )

    # 2) 결과 JSON(payload) 구성 및 저장
    out_root = Path(output_dir) / run_name
    layer_out_dir = out_root / "layer_out"
    viz_dir = out_root / "viz"
    layer_json_path = layer_out_dir / "layers.json"

    image_stem = Path(image_path).stem

    payload = {
        "meta": {
            "disp_path": str(disp_path),
            "bbox_path": str(bbox_path),
            "image_path": str(image_path),
            "fx": fx,
            "baseline": baseline,
            "z_front": z_front,
            "spacing": spacing,
            "tol_m": tol_m,
            "min_layer": min_layer,
            "max_layer": max_layer,
            "method": method,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "results": results,  # model.run_layers_from_arrays()가 만드는 dict 리스트 그대로 활용
    }
    save_json(payload, layer_json_path)

    # 3) 시각화 실행 (model.visualize_layer_result)
    # visualize_layer_result는 args.left_imgs를 참조하므로, 간단히 SimpleNamespace로 전달
    args = SimpleNamespace(left_imgs=image_path)

    # bbox는 .npy 경로 그대로 넘겨도 되고, 미리 np.load 해서 넘겨도 됨
    saved_viz_path = visualize_layer_result(
        args=args,
        bbox_npy=bbox_path,          # 혹은 np.load(bbox_path)
        layer_json=payload,          # dict를 바로 전달(파일 경로도 가능)
        output_dir=str(output_dir),
        run_name=str(run_name),
    )

    # 4) (옵션) GT 기반 메트릭 계산 & 리포트 저장
    #    - GT가 주어진 경우에만 수행. (쉘 스크립트는 변경 없이도 동작)
    metrics_json_path = None
    metrics_png_path = None
    if gt_path is not None and os.path.exists(gt_path):
        try:
            ratios = compute_floor_ratios(
                results=results,
                gt_path=gt_path,
                min_layer=min_layer,
                max_layer=max_layer,
            )
            
            # save_floor_ratios_report가 반환값이 없을 수 있어 경로는 미리 계산해 둔다
            metrics_dir = Path(output_dir) / run_name / "metrics"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_json_path = metrics_dir / f"floor_ratios_{image_stem}.json"
            metrics_png_path = metrics_dir / f"floor_acc_{image_stem}.png"

            save_floor_ratios_report(
                ratios=ratios,
                save_root=output_dir,
                run_name=run_name,
                base_name=image_stem,
            )
        except Exception as e:
            print(f"[WARN] metrics generation failed: {e}")

    elapsed = time.time() - t0
    print(f"[DONE] Pipeline completed in {elapsed:.3f}s")
    print(f"  - JSON : {layer_json_path}")
    print(f"  - VIZ  : {saved_viz_path}")
    if metrics_json_path:
        print(f"  - METR : {metrics_json_path}")
    if metrics_png_path:
        print(f"  - CHART: {metrics_png_path}")

    return {
        "json_path": str(layer_json_path),
        "viz_path": str(saved_viz_path),
        "metrics_json_path": str(metrics_json_path) if metrics_json_path else None,
        "metrics_png_path": str(metrics_png_path) if metrics_png_path else None,
        "elapsed_sec": elapsed,
    }

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser("Layer pipeline (test)")
    p.add_argument("--disp", required=True, help="Path to disparity .npy")
    p.add_argument("--bbox", required=True, help="Path to bbox .npy")
    p.add_argument("--image", required=True, help="Path to left image (for overlay)")
    p.add_argument("--output_dir", default="result")
    p.add_argument("--run_name", default="run")

    p.add_argument("--fx", type=float, default=1033.0)
    p.add_argument("--baseline", type=float, default=0.06)
    p.add_argument("--z_front", type=float, default=1.50)
    p.add_argument("--spacing", type=float, default=0.15)
    p.add_argument("--tol_m", type=float, default=0.075)
    p.add_argument("--min_layer", type=int, default=1)
    p.add_argument("--max_layer", type=int, default=3)
    p.add_argument("--method", type=str, default="distribution", choices=["center", "median", "distribution"])
    
    p.add_argument("--gt", type=str, default=None, help="Path to GT file for per-floor accuracy report (optional)")
    args = p.parse_args()

    run_pipeline(
        disp_path=args.disp,
        bbox_path=args.bbox,
        image_path=args.image,
        output_dir=args.output_dir,
        run_name=args.run_name,
        fx=args.fx,
        baseline=args.baseline,
        z_front=args.z_front,
        spacing=args.spacing,
        tol_m=args.tol_m,
        min_layer=args.min_layer,
        max_layer=args.max_layer,
        method=args.method,
        gt_path=args.gt,
    )