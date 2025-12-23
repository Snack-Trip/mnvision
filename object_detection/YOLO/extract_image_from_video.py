import argparse
import cv2
import os
import numpy as np
from skimage.metrics import structural_similarity as ssim
import random
import shutil
from glob import glob

BASE_DIR = "/abr/coss32/workspace"
VIDEO_DIR = f"{BASE_DIR}/dataset/raw_video"
OUTPUT_DIR = f"{BASE_DIR}/dataset/extracted_images_삭제하셈"
FPS_EXTRACT = 14  # 초당 추출할 프레임 수
SSIM_THRESHOLD = 0.90  # SSIM 유사도 기준 (1.0=완전히 동일, 낮을수록 다름)

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
IMAGE_EXTS = [".jpg", ".jpeg", ".png"]
LABEL_EXT = ".txt"


def load_video(video_name):
    cap = cv2.VideoCapture(f"{VIDEO_DIR}/{video_name}.mp4")
    if not cap.isOpened():
        raise Exception("비디오 파일을 열 수 없습니다.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"원본 : {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
    print(f"int변환: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"원본 FPS: {fps}, 총 프레임 수: {total_frames}, 크기: {width}x{height}")
    return cap, fps, total_frames, width, height


def extract_image_from_video(cap, video_name, fps, width):
    # 추출 간격 계산
    frame_interval = int(fps / FPS_EXTRACT) if FPS_EXTRACT < fps else 1
    frame_interval = max(frame_interval, 1)

    frame_count = 0
    saved_count = 0
    prev_gray = None

    left_output_dir = f"{OUTPUT_DIR}/left/{video_name}"
    right_output_dir = f"{OUTPUT_DIR}/right/{video_name}"

    os.makedirs(left_output_dir, exist_ok=True)
    os.makedirs(right_output_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            left_frame = frame[:, : width // 2 - 1]  # 왼쪽 절반
            right_frame = frame[:, width // 2 :] # 오른쪽 절반

            gray = cv2.cvtColor(left_frame, cv2.COLOR_BGR2GRAY)  # 그레이스케일 변환

            if prev_gray is not None:
                score = ssim(prev_gray, gray)  # 이전 프레임과 SSIM 계산

                if score > SSIM_THRESHOLD:  # 거의 같은 장면이면 저장하지 않음
                    frame_count += 1
                    continue

            prev_gray = gray  # 이전 프레임 갱신

            filename = f"{video_name}_frame_{saved_count:05d}.png"
            left_filepath = os.path.join(left_output_dir, filename)
            cv2.imwrite(left_filepath, left_frame)

            right_filepath = os.path.join(right_output_dir, filename)
            cv2.imwrite(right_filepath, right_frame)
            
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"총 {saved_count}장의 프레임을 저장했습니다.")

def main():
    parser = argparse.ArgumentParser(description="YOLO 데이터셋 생성")
    parser.add_argument("--video_name", required=True)

    args = parser.parse_args()

    try:
        cap, fps, total_frames, width, height = load_video(args.video_name)
        extract_image_from_video(cap, args.video_name, fps, width)
    except Exception as e:
        print(f"오류 발생: {e}")
        raise


if __name__ == "__main__":
    main()
