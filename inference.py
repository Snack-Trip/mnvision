import os
import time
import argparse
from pathlib import Path
import importlib

from stereo_undistort_3.undistort_single import undistort_stereo_images
from stereo_undistort_3.stereo_rectify import rectify_stereo_images
from object_detection.model import detect_objects
from layer_estimation.model import layer_estimation
# from _layer_estimation.cho.cho_inference import cho_layer_estimation 
from layer_estimation.visualization import visualize_layer_result
from layer_estimation.height_hist import draw_layers_floor


def inference(args):
    """
    입력받은 스테레오 이미지에서 상자 객체를 인식하고 각 상자 별 층수를 리턴합니다.
    """
    # 실험 폴더 및 이름 지정
    output_dir = "/abr/coss32/workspace/result"
    run_name = time.strftime("%Y%m%d-%H%M%S")

    # -------------------------------
    # 1단계 : 입력 이미지 불러와서 왜곡 보정
    # -------------------------------
    args.left_imgs, args.right_imgs = undistort_stereo_images(
        args.left_imgs,
        args.right_imgs,
        calib_dir="/abr/coss32/workspace/stereo_undistort_3/calibration_results_60mm",
        alpha=1.0,
    )

    # -------------------------------
    # 2단계 : 객체 인식
    # -------------------------------
    bbox_npy, detection_time = detect_objects(
        image=args.left_imgs,
        output_dir=output_dir,
        run_name=run_name
    )

    # -------------------------------
    # 3단계 : 깊이 추론 (동적 모델 import)
    # -------------------------------
    model_paths = {
        "defom": "depth_estimation.inf_depth_model.DEFOM_Stereo.model",
        "mocha": "depth_estimation.inf_depth_model.MoCha_Stereo.model",
        "selective": "depth_estimation.inf_depth_model.Selective_Stereo.model",
        "sgbm": "depth_estimation.inf_depth_model.SGBM.model",
        "stereobm": "depth_estimation.inf_depth_model.StereoBM.model",
    }

    model_key = args.depth_model.lower()
    if model_key not in model_paths:
        raise ValueError(f"Invalid depth model: {model_key}. Choose from {list(model_paths.keys())}")

    # 동적 import
    model_module = importlib.import_module(model_paths[model_key])
    depth_estimation = getattr(model_module, "depth_estimation")

    print(f"\n✅ Using depth model: {model_key.upper()} ({model_paths[model_key]})")
    print("------------------------------------------------------------")

    disp_pr, estimation_time = depth_estimation(args, output_dir=output_dir, run_name=run_name)

    # -------------------------------
    # 3.5단계 : bbox 단위 depth 평면화
    # -------------------------------
    from depth_flatten import flatten_bbox_depths
    disp_pr = flatten_bbox_depths(disp_pr, bbox_npy)  # 평면화된 depth map 반환

    # -------------------------------
    # 4단계 : 층수 추론
    # -------------------------------
    out_json, inference_time = layer_estimation(
        args,
        disparity_map_npy=disp_pr,
        bbox_npy=bbox_npy
    )
    # out_json, inference_time = cho_layer_estimation(
    #     args,
    #     disparity_map_npy=disp_pr,
    #     bbox_npy=bbox_npy,
    #     checkpoint_path="/abr/coss32/workspace/_layer_estimation/checkpoints/best_cho_model_20251129_193828.pt"
    # )

    # print("==== out json ====")
    # print(out_json)
    # print("==== out json end ====")

    # -------------------------------
    # 5단계 : 결과 출력 및 시각화
    # -------------------------------
    final_img = visualize_layer_result(
        args,
        bbox_npy=bbox_npy,
        layer_json=out_json,
        output_dir=output_dir,
        run_name=run_name
    )

    draw_layers_floor(
        args,
        bbox_array=bbox_npy,
        output_dir=output_dir,
        run_name=run_name,
        disp_map=disp_pr,
        base_name=Path(args.left_imgs).stem,
        save_scatter3d=True,
        scatter_max_points=30000,
    )

    # -------------------------------
    # 로그 출력
    # -------------------------------
    print(f"==============================")
    print(f"왼쪽 이미지 경로: {args.left_imgs}")
    print(f"오른쪽 이미지 경로: {args.right_imgs}")
    print(f"최종 결과 이미지 경로: {final_img}")
    print(f"총 소요시간 : {detection_time + estimation_time + inference_time:.2f} 초")
    print(f"단계별 소요시간")
    print(f"  객체 인식 : {detection_time:.2f}")
    print(f"  깊이 추론 : {estimation_time:.2f}")
    print(f"  층수 추론 : {inference_time:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--left_imgs', default="/abr/coss32/workspace/dataset/extracted_images/left/3x3x3_random/3x3x3_random_frame_00010.png")
    parser.add_argument('--right_imgs', default="/abr/coss32/workspace/dataset/extracted_images/right/3x3x3_random/3x3x3_random_frame_00010.png")
    parser.add_argument('--gt_path', default="/abr/coss32/workspace/dataset/layers/3x3x3_random/3x3x3_random_frame_00010.txt")
    parser.add_argument(
        '--depth_model',
        choices=['mocha', 'defom', 'selective', 'stereobm', 'sgbm'],
        default='defom',
        help='choose which depth estimation model to use (default: defom)'
    )
    args = parser.parse_args()

    inference(args)
