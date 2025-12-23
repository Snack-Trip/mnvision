import os
import argparse
from ultralytics import YOLO

# 경로 설정
base_dir = "/abr/coss32/workspace"
yolo_output_dir = f"{base_dir}/object_detection/YOLO/yolo_output"  # 학습/추론 결과 저장
source_dir = f"{base_dir}/dataset/extracted_images/left"
result_run_dir = f"{base_dir}/dataset/labels"


def convert_and_save_labels(results, label_output_dir):
    """
    YOLO predict 결과를 라벨 파일 형태로 변환하여 저장합니다.

    Args:
        results (list): model.predict()의 반환 값 (Results 객체의 리스트)
        label_output_dir (str): 라벨 파일을 저장할 디렉토리 경로
    """
    os.makedirs(label_output_dir, exist_ok=True)
    
    for result in results:
        # 1. 원본 이미지 크기 확인
        img_h, img_w = result.orig_shape
        
        # 2. 결과 추출: [x1, y1, x2, y2, confidence, class_id]
        if result.boxes is None or len(result.boxes) == 0:
            # 감지된 객체가 없으면 빈 파일 생성 (또는 건너뛰기)
            print(f"객체 없음: {os.path.basename(result.path)}")
            continue

        detections = result.boxes.data.cpu().numpy()
        
        # 3. 파일 이름 설정
        image_name = os.path.basename(result.path)
        label_filename = os.path.splitext(image_name)[0] + '.txt'
        label_path = os.path.join(label_output_dir, label_filename)
        
        label_lines = []
        
        for det in detections:
            x1, y1, x2, y2, confidence, class_id = det
            class_id = int(class_id)
            
            # 중심 좌표 (절대값)
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # 너비, 높이 (절대값)
            w = x2 - x1
            h = y2 - y1
            
            # 정규화 (Normalization: 0.0 ~ 1.0)
            x_norm = center_x / img_w
            y_norm = center_y / img_h
            w_norm = w / img_w
            h_norm = h / img_h
            
            # 5. 라벨 라인 생성
            line = f"{class_id} {x_norm:.6f} {y_norm:.6f} {w_norm:.6f} {h_norm:.6f}\n"
            label_lines.append(line)
        
        # 6. 파일 저장
        with open(label_path, 'w') as f:
            f.writelines(label_lines)
            
    print(f"✅ 총 {len(results)}개 이미지에 대한 라벨 파일이 '{label_output_dir}'에 저장되었습니다.")


def predict_model(model_name, video_name):
    model_output_dir = os.path.join(yolo_output_dir, model_name)
    train_output_dir = os.path.join(model_output_dir, "train")
    predict_output_dir = os.path.join(model_output_dir, "predict")
    label_output_dir = os.path.join(result_run_dir, video_name)

    os.makedirs(predict_output_dir, exist_ok=True)

    # 학습된 best.pt 로드
    best_model_path = os.path.join(train_output_dir, "results", "weights", "best.pt")
    best_model = YOLO(best_model_path)

    source = f"{source_dir}/{video_name}"
    
    results = best_model.predict(
        source=source,
        project=predict_output_dir,
        name="results_best",
        exist_ok=True,
        save_txt=False, # 자동 저장 비활성화
        save=False,      # 이미지 시각화 결과는 저장 (선택 사항)
        device=0
    )
    
    print("\n--- YOLO 결과 → 라벨 포맷 수동 변환 및 저장 ---")
    convert_and_save_labels(results, label_output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="yolov5mu")
    parser.add_argument("--video_name", required=True)

    args = parser.parse_args()

    predict_model(args.model_name, args.video_name)
