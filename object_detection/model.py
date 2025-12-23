import cv2
import numpy as np
import time
from ultralytics import YOLO

model_path = "/abr/coss32/workspace/object_detection/best.pt"  # yolov8s

"""
NOTE
dataset/labels -> 절대좌표
dataset/bboxes -> 상대좌표 (이미지 W, H 값 필요)
"""

def detect_objects(mode="predict", image=None, conf=0.25, output_dir=None, run_name=None, verbose=False, ):
    """
    YOLO 모델을 이용한 객체 인식

    Args:
        image: left image npy
        conf: confidence (default: 0.25)

    Returns:
        bbox_npy: 인식된 객체들의 bbox npy
        total_time: 총 수행시간 (초)
    """
    model = YOLO(model_path)

    _output_dir = output_dir if output_dir is not None else "runs/detect"
    _run_name = f"{run_name}/object" if run_name is not None else "predict"

    # 시작 시간 측정
    detect_start = time.time()

    # source가 단일 이미지라 len(results) == 0임
    results = model.predict(
        source=image,
        conf=conf,
        project=_output_dir,
        name=_run_name,
        save=True,
        verbose=False,
        device=0,
        exist_ok=True
    )

    # 종료 시간 측정 및 전체 시간 계산
    detect_end = time.time()
    total_time = detect_end - detect_start

    bboxes = []  # 인식된 객체들을 저장할 변수
    save_dir = ''
    image_name = image.split('/')[-1].split('.')[0]

    for result in results:
        # 인식된 객체가 없는 경우를 처리
        if result.boxes is None or len(result.boxes) == 0:
            print(f"이미지 '{left_image.split('/')[-1]}' 에서 인식된 객체가 없습니다.")
            continue

        detections = result.boxes.data  # [x1, y1, x2, y2, confidence, class_id]
        class_names = result.names

        if verbose:
            print(f"이미지 크기: {result.orig_shape[1]}x{result.orig_shape[0]} 픽셀")
            print(f"총 감지된 객체 수: {len(detections)}개")
            print(f"감지된 클래스 목록: {class_names}")
            print("\n[감지된 객체별 상세 정보]")

        for i, det in enumerate(detections):
            x1, y1, x2, y2, confidence, class_id = det.cpu().numpy()
            bboxes.append([x1, y1, x2, y2])

            class_name = class_names[int(class_id)]  # package여야 함
            if class_name != "package":
                continue

            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            if verbose:
                print(f"--- 객체 #{i+1} ---")
                print(f"  클래스: {class_name} (ID: {class_id})")
                print(f"  신뢰도(Confidence): {confidence:.4f}")
                # 바운딩 박스 좌표 (Top-Left: x1, y1 | Bottom-Right: x2, y2)
                print(f"  바운딩 박스: x1={x1}, y1={y1}, x2={x2}, y2={y2}")

        if verbose:
            print(f"\n저장된 결과 이미지 경로: {result.save_dir}/{image_name}.jpg")
        save_dir = result.save_dir

    

    if verbose:
        print(f"\nYOLO 수행 완료. 총 수행시간: {total_time:.2f}초")
    
    bbox_npy= np.array(bboxes, dtype=np.float32)
    bbox_npy = sort_boxes_row_dynamic(bbox_npy)

    if save_dir is not None:
        np.save(f"{result.save_dir}/{image_name}_bbox.npy", bbox_npy)
    
    return bbox_npy, total_time

def sort_boxes_row_dynamic(bbox_npy, height_ratio = 0.3, verbose = False):
    """
    인식된 객체들의 bbox 좌표를 기반으로 Row-Major 순서로 정렬하고 위치 번호를 부여
    Y_THRESHOLD는 인식된 모든 객체의 평균 높이의 'height_ratio'로 설정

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


def draw_bboxes_on_image(image_path: str, final_npy: np.ndarray, output_path: str):
    """
    원본 이미지 위에 final_npy의 bbox와 (행, 열) 라벨을 그림

    Args:
        image_path (str): 원본 이미지 파일 경로
        final_npy (np.ndarray): [x1, y1, x2, y2, row_index, col_index, box_index] 형태의 배열
        output_path (str): 결과 이미지를 저장할 경로
    """
    # 이미지 불러오기
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"오류: 이미지를 로드할 수 없습니다. 경로: {image_path}")
        return

    # 설정
    bbox_color = (0, 255, 0)        # BGR: Green
    text_color = (255, 255, 255)    # BGR: White
    fill_color = (0, 255, 0)        # BGR: Green (라벨 배경)
    thickness = 2
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1

    for box in final_npy:
        x1, y1, x2, y2 = map(int, box[:4])
        label = f"({int(box[4])}, {int(box[5])})"
        
        # 바운딩 박스 그리기
        cv2.rectangle(img, (x1, y1), (x2, y2), bbox_color, thickness)

        # 라벨 텍스트 크기 계산 (라벨 배경 박스 크기 결정을 위해)
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        # 라벨 배경 박스 좌표
        # 라벨은 bbox의 좌상단(x1, y1) 위쪽에 표시
        # x1_text_start, y1_text_start는 텍스트 박스의 좌상단
        # x2_text_end, y2_text_end는 텍스트 박스의 우하단
        x1_text_start = x1
        y1_text_start = y1 - text_h - baseline
        
        # y1_text_start가 이미지 경계를 넘어가지 않도록 조정
        if y1_text_start < 0:
            y1_text_start = y1 + thickness  # 박스 안쪽 상단에 표시
            
        x2_text_end = x1_text_start + text_w + 10 # 텍스트 양쪽에 여백
        y2_text_end = y1_text_start + text_h + 5

        # 6. 라벨 배경 채우기
        cv2.rectangle(img, 
                      (x1_text_start, y1_text_start), 
                      (x2_text_end, y2_text_end), 
                      fill_color, -1) # thickness=-1은 채우기

        # 7. 라벨 텍스트 넣기
        cv2.putText(img, 
                    label, 
                    (x1_text_start + 5, y1_text_start + text_h), # x+5: 좌측 여백, y+h: 텍스트 시작 위치 조정
                    font, 
                    font_scale, 
                    text_color, 
                    thickness, 
                    cv2.LINE_AA)

    # 결과 이미지 저장
    cv2.imwrite(output_path, img)
    print(f"\n시각화된 결과 이미지가 저장되었습니다: {output_path}")

if __name__ == "__main__":
    img_path = "/abr/coss32/workspace/dataset/extracted_images/left/3x3x3_one/3x3x3_one_frame_00000.png"
    bbox_npy, total_time = detect_objects(image=img_path, verbose=True)
    final_npy = sort_boxes_row_dynamic(bbox_npy)
    output_path = "/abr/coss32/workspace/object_detection/runs/detect/predict/_3x3x3_one_frame_00000.jpg"
    draw_bboxes_on_image(img_path, final_npy, output_path)
