import numpy as np
import json
import os
import re
from collections import Counter
import argparse

from model import layer_estimation

def logging_result(result_json_filepath, base_name, gt_floor, pred_results):
    """
    예측 값과 정답 값을 base_name 별로 json 형식의 파일에 저장
    
    Args:
        base_name : 입력된 파일 이름
        gt_floor : 정답 층수 배열
        pred_results : 예측 결과 객체
    """
    data = {}

    pred_floor = [d['layer'] for d in pred_results]
    estimate_height = [d['depth_m'] for d in pred_results]  # 추론 높이
    gt_height = [0.15 * f for f in gt_floor]                # 실제 높이

    if os.path.exists(result_json_filepath):
        with open(result_json_filepath, 'r', encoding='utf-8') as f:
            file_content = f.read().strip()
            data = json.loads(file_content) if file_content else {}
    
    
    new_entry = {
        "gt_floor": gt_floor,
        "pred_floor": pred_floor,
        "estimate_height": estimate_height,
        "gt_height": gt_height,
        "diff_height": [abs(gt - pred) for gt, pred in zip(gt_height, estimate_height)]
    }

    data[base_name] = new_entry 
    
    with open(result_json_filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def evaluate_per_image(gt_floor, pred_floor):
    """
    이미지 단위로 평가
    """
    gt_floor = np.array(gt_floor)
    pred_floor = np.array(pred_floor)

    obj_accuracy = np.mean(pred_floor == gt_floor)   # 객체 단위 정확도
    all_correct = np.all(pred_floor == gt_floor)     # 모든 객체가 맞았는가
    mae = np.mean(np.abs(pred_floor - gt_floor))     # 평균 절대 오차
    rmse = np.sqrt(np.mean((pred_floor - gt_floor) ** 2))  # RMSE

    gt_count = Counter(gt_floor)
    pred_count = Counter(pred_floor)

    """
    TP: 예측 박스 중 실제 정답 박스와 '같은 층으로' 매칭된 경우
    FP: 실제에는 없는데 잘못 탐지된 박스
    FN: 실제에는 있는데 탐지하지 못한 박스
    """
    tp = sum(min(gt_count[layer], pred_count[layer]) for layer in set(gt_count.keys()) | set(pred_count.keys()))
    fp = len(pred_floor) - tp
    fn = len(gt_floor) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0


    return {
        "obj_accuracy": obj_accuracy,
        "all_correct": all_correct,
        "mae": mae,
        "rmse": rmse,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn
    }

def evaluate_from_logged_results(depth_model, result_json_filepath):
    """
    전체 test set 성능을 계산
    """
    with open(result_json_filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 기존 데이터에서 이미지별 결과만 추출 (최종 통계가 이미 있는 경우 제외)
    image_entries = {
        k: v for k, v in data.items()
        if isinstance(v, dict) and "gt_floor" in v and "pred_floor" in v
    }

    all_obj_accuracies, all_mae, all_rmse = [], [], []
    all_image_correct, all_precisions, all_recalls, all_f1 = [], [], [], []
    total_tp, total_fp, total_fn = 0, 0, 0

    for base_name, result in image_entries.items():
        gt_floor = result["gt_floor"]
        pred_floor = result["pred_floor"]

        # ground truth가 비어 있으면 스킵
        if len(gt_floor) == 0:
            print(f"[SKIP] {base_name}: gt_floor 비어 있음 (pred={len(pred_floor)})")
            continue
        
        metrics = evaluate_per_image(gt_floor, pred_floor)
        all_obj_accuracies.append(metrics["obj_accuracy"])
        all_mae.append(metrics["mae"])
        all_rmse.append(metrics["rmse"])
        all_image_correct.append(metrics["all_correct"])
        all_precisions.append(metrics["precision"])
        all_recalls.append(metrics["recall"])
        all_f1.append(metrics["f1"])

        total_tp += metrics["tp"]
        total_fp += metrics["fp"]
        total_fn += metrics["fn"]

        print(f"[{base_name}] 객체정확도: {metrics['obj_accuracy']:.2f}, F1: {metrics['f1']:.2f}, "
              f"TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}")

    mean_obj_acc = np.nanmean(all_obj_accuracies) * 100
    mean_mae = np.nanmean(all_mae)
    mean_rmse = np.nanmean(all_rmse)
    image_accuracy = (np.sum(all_image_correct) / len(all_image_correct)) * 100
    mean_precision = np.mean(all_precisions)
    mean_recall = np.mean(all_recalls)
    mean_f1 = np.mean(all_f1)

    # --- 전체 TP/FP/FN 기반 최종 F1 ---
    total_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    total_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    total_f1 = (2 * total_precision * total_recall) / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0

    print("\n=== 전체 테스트 세트 결과 ===")
    print(f"객체 단위 평균 정확도: {mean_obj_acc:.2f}%")
    print(f"이미지 단위 전체 일치 비율: {image_accuracy:.2f}%")
    print(f"평균 MAE: {mean_mae:.3f}")
    print(f"평균 RMSE: {mean_rmse:.3f}")
    print(f"평균 Precision: {mean_precision:.3f}")
    print(f"평균 Recall: {mean_recall:.3f}")
    print(f"평균 F1 Score (이미지 단위 평균): {mean_f1:.3f}")
    print(f"최종 Detection F1 Score (전체 TP/FP/FN 기준): {total_f1:.3f}")

    data["summary"] = {
        "model": depth_model,
        "obj_accuracy(%)": mean_obj_acc,
        "image_accuracy(%)": image_accuracy,
        "mae": mean_mae,
        "rmse": mean_rmse,
        "mean_precision": mean_precision,
        "mean_recall": mean_recall,
        "mean_f1": mean_f1,
        "final_f1": total_f1,
        "num_images": len(image_entries),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn
    }

    with open(result_json_filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    print(f"\n📁 결과가 '{result_json_filepath}' 파일에 저장되었습니다.")

    return {
        "obj_accuracy": mean_obj_acc,
        "image_accuracy": image_accuracy,
        "mae": mean_mae,
        "rmse": mean_rmse,
        "precision": mean_precision,
        "recall": mean_recall,
        "mean_f1": mean_f1,
        "final_f1": total_f1
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--verbose', default=False)
    parser.add_argument('--depth_model', required=True)
    parser.add_argument('--result_json_filepath', default="validate_result.json")
    args = parser.parse_args()

    if args.verbose:
        print("Start")
        
    # result 파일 초기화
    if os.path.exists(args.result_json_filepath):
        os.remove(args.result_json_filepath)
    
    base_dir = "/abr/coss32/workspace/dataset/layer_dataset"
    image_dataset_dir = f"{base_dir}/images"

    video_names = [d for d in os.listdir(image_dataset_dir) if os.path.isdir(os.path.join(image_dataset_dir, d))]

    for video_name in video_names:
        image_dir = f"{base_dir}/images/{video_name}"
        bbox_npy_dir = f"{base_dir}/bbox/{video_name}"
        disp_map_dir = f"{base_dir}/disparity_map/{video_name}/{args.depth_model}"
        gt_txt_dir = f"{base_dir}/layers/{video_name}"

        for image_filename in os.listdir(image_dir):
            target_image_path = os.path.join(image_dir, image_filename)

            if args.verbose:
                print(target_image_path)
            
            # target image와 대응되는 파일들을 가져옴
            base_name, _ = os.path.splitext(image_filename)
            if base_name == ".DS_Store":
                continue
            
            target_bbox_path = os.path.join(bbox_npy_dir, f"{base_name}.npy")
            target_disparity_path = os.path.join(disp_map_dir, f"{base_name}.npy")
            target_layer_path = os.path.join(gt_txt_dir, f"{base_name}.txt")

            if not os.path.exists(target_bbox_path):
                print(f"[SKIP] BBox 파일 없음: {target_bbox_path}")
                continue 

            if not os.path.exists(target_disparity_path):
                print(f"[SKIP] Disparity 파일 없음: {target_disparity_path}")
                continue

            if not os.path.exists(target_layer_path):
                print(f"[SKIP] GT Layer 파일 없음: {target_layer_path}")
                continue

            try:
                disparity_map = np.load(target_disparity_path)
            except Exception as e:
                print(f"[경고] Disparity map 로드 실패 ({target_disparity_path}) - {e}")
                disparity_map = None

            try:
                bbox = np.load(target_bbox_path)
            except Exception as e:
                print(f"[경고] BBox 로드 실패 ({target_bbox_path}) - {e}")
                bbox = None

            gt_floor = []
            with open(target_layer_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data_dict = json.loads(line)
                            gt_floor.append(data_dict["layer"])
                        except json.JSONDecodeError as e:
                            print(f"경고: JSON 파싱 오류 발생 - 줄: '{line}', 오류: {e}")
                        except KeyError:
                            print(f"경고: 'layer' 키가 없습니다 - 줄: '{line}'")
            
            pred_results, _ = layer_estimation(None, disparity_map, bbox)

            # 파일에 추가
            logging_result(args.result_json_filepath, base_name, gt_floor, pred_results)
    
    if args.verbose:
        print("Summary..")
    summary = evaluate_from_logged_results(args.depth_model, args.result_json_filepath)