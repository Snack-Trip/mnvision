import numpy as np
import os
import glob
from pathlib import Path

BASE_DIR = "/abr/coss32/workspace"
LABEL_DIR = f"{BASE_DIR}/dataset/labels"
OUTPUT_DIR = f"{BASE_DIR}/dataset/bboxes"

def read_yolo_labels_from_txt(file_path):
    """
    YOLO 라벨 파일(.txt)을 읽어 [[class_id, cx, cy, w, h], ...] 형태의
    리스트(yolo_data_input 형식)로 변환하여 반환합니다.
    
    Args:
        file_path: YOLO 라벨 파일(.txt)의 경로
    
    Returns
        List[List[float]] 형태의 데이터
    """
    yolo_labels = []
    
    try:
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                
                if not parts:
                    continue

                label_data = [float(p) for p in parts]
                
                if len(label_data) == 5:
                    yolo_labels.append(label_data)
                else:
                    print(f"경고: 유효하지 않은 형식의 라인 감지 후 건너뜀: {line.strip()}")
                    
    except FileNotFoundError:
        print(f"오류: 파일을 찾을 수 없습니다: {file_path}")
        return []
        
    return yolo_labels

def sort_boxes_row_dynamic(bbox_npy, height_ratio = 0.3, verbose = False) -> np.ndarray:
    """
    인식된 객체들의 bbox 좌표를 기반으로 Row-Major 순서로 정렬하고 위치 번호를 부여합니다.
    Y_THRESHOLD는 인식된 모든 객체의 평균 높이의 'height_ratio'로 동적 설정됩니다.

    Args:
        bbox_npy: [N, 4] 형태의 NumPy 배열 ([x1, y1, x2, y2])
        height_ratio: Y_THRESHOLD를 설정할 때 사용할 평균 높이 대비 비율 (기본값: 0.3 = 30%)
    
    Returns:
        [N, 6] 형태의 NumPy 배열 ([x1, y1, x2, y2, row_index, box_index])
    """
    if bbox_npy.shape[0] == 0:
        return np.empty((0, 8), dtype=np.float32)

    # 중심 좌표 계산
    x1, y1, x2, y2 = bbox_npy[:, 0], bbox_npy[:, 1], bbox_npy[:, 2], bbox_npy[:, 3]
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    # 객체 하나의 높이를 기준으로 Y_THRESHOLD 값 설정
    avg_height = np.mean(y2 - y1)
    Y_THRESHOLD = avg_height * height_ratio
    
    if verbose:
        print(f"[정보] 평균 객체 높이: {avg_height:.2f} 픽셀")
        print(f"[정보] 동적 Y_THRESHOLD 설정: {Y_THRESHOLD:.2f} 픽셀 ({height_ratio*100}%)")
    
    temp_data = np.hstack((bbox_npy, cx[:, np.newaxis], cy[:, np.newaxis]))
    
    # cy를 기준으로 전체 데이터를 정렬 (상단 행부터 처리)
    temp_data = temp_data[np.argsort(temp_data[:, 5])] 

    rows = []
    current_row = []
    
    # 상자들을 순회하며 Y-좌표가 비슷한 상자를 같은 행(Row)으로 그룹화
    for i in range(len(temp_data)):
        box = temp_data[i]
        
        if not current_row:
            current_row.append(box)
        else:
            # 현재 행의 평균 cy를 기준으로 비교
            avg_cy = np.mean([b[5] for b in current_row])
            
            # 기준 상자와 현재 상자의 cy 차이가 Y_THRESHOLD보다 작으면 같은 행
            if abs(box[5] - avg_cy) < Y_THRESHOLD:
                current_row.append(box)
            else:
                # 새로운 행 시작 (이전 행을 저장하고 초기화)
                rows.append(current_row)
                current_row = [box]
    
    # 마지막 행 추가
    if current_row:
        rows.append(current_row)

    final_sorted_boxes = []
    box_index_counter = 1
    
    for row_index, row in enumerate(rows):
        # 현재 행(row)을 cx(중심 x) 좌표 기준으로 정렬 (왼쪽 -> 오른쪽)
        row_npy = np.array(row)
        row_npy_sorted = row_npy[np.argsort(row_npy[:, 4])] 

        for col_index, box in enumerate(row_npy_sorted):            
            final_box_data = np.concatenate([box[:4], [int(row_index)], [int(col_index)], [int(box_index_counter)]])
            final_sorted_boxes.append(final_box_data)

            box_index_counter += 1

    return np.array(final_sorted_boxes, dtype=np.float32)

def convert_yolo_labels_to_yolo_output_npy(
    image_width,
    image_height,
    yolo_labels,
):
    """
    YOLO 포맷의 라벨링 데이터(정규화된 좌표)를 YOLO 추론 결과와 동일한 
    절대 픽셀 좌표와 정보([x1, y1, x2, y2, confidence, class_id])가 포함된 npy 배열로 반환

    Args:
        image_width: 원본 이미지의 너비 (W)
        image_height: 원본 이미지의 높이 (H)
        yolo_labels: [[class_id, cx, cy, w, h], ...] 형식의 리스트.
        default_confidence: 라벨링 데이터에 부여할 기본 신뢰도 (1.0)
    
    Returns:
        numpy 배열
    """
    detections = []

    for label in yolo_labels:
        class_id = int(label[0]) 
        cx, cy, w, h = label[1:] 

        # 정규화된 좌표를 절대 픽셀 좌표로 변환
        x1 = image_width * (cx - w / 2)
        y1 = image_height * (cy - h / 2)
        x2 = image_width * (cx + w / 2)
        y2 = image_height * (cy + h / 2)
        
        detections.append([x1, y1, x2, y2])

    return np.array(detections, dtype=np.float32)


if __name__ == "__main__":
    all_video_name = [
        "2x2x3_random_1", "2x3x3_one", "2x3x3_one_1", "2x3x3_random", "2x3x4", "3x3x3_one", "3x3x3_random",
        "60mm_r1_S_20251024_164240", "150mm_2_S_20251024_153520", "150mm_r_S_20251024_154248", 
        "300mm_r1_S_20251024_152200", "300mm_S_20251024_151157"
    ]

    for target_video_name in all_video_name:
        label_dir = f"{LABEL_DIR}/{target_video_name}"
        output_dir = f"{OUTPUT_DIR}/{target_video_name}"
        
        # FIXME 원본 이미지 크기
        W, H = 1920, 1080 

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        label_files = glob.glob(os.path.join(label_dir, "*.txt"))

        for label_path in label_files:
            file_name = os.path.basename(label_path)
            npy_file_name = file_name.replace(".txt", ".npy")
            
            output_path = os.path.join(output_dir, npy_file_name)
            
            yolo_data_input = read_yolo_labels_from_txt(label_path)
            
            if not yolo_data_input:
                print(f"SKIP 라벨 파일이 비어 있거나 읽을 수 없습니다.")
                continue
            
            output_npy = convert_yolo_labels_to_yolo_output_npy(W, H, yolo_data_input)
            final_npy = sort_boxes_row_dynamic(output_npy)
            
            np.save(output_path, final_npy)
            
            print(f"성공: 객체 {len(final_npy)}개, 저장 경로: {output_path}")
