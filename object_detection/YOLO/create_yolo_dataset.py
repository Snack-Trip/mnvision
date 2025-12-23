import os
import random
import shutil
from glob import glob

base_dir = "/abr/coss32/workspace"
IMG_DATA_DIR = f"{base_dir}/dataset/extracted_images/left"
LABEL_DATA_DIR = f"{base_dir}/dataset/labels"
YOLO_OUTPUT_DIR = f"{base_dir}/dataset/yolo_dataset"

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
IMAGE_EXTS = [".jpg", ".jpeg", ".png"]
LABEL_EXT = ".txt"


def create_yolo_dataset():
    # 기존 YOLO 출력 폴더 삭제 후 새로 생성
    if os.path.exists(YOLO_OUTPUT_DIR):
        print(f"🧹 기존 YOLO 데이터셋 폴더 삭제 중: {YOLO_OUTPUT_DIR}")
        shutil.rmtree(YOLO_OUTPUT_DIR)
    os.makedirs(YOLO_OUTPUT_DIR, exist_ok=True)

    # 출력 폴더 구조 생성
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(YOLO_OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(YOLO_OUTPUT_DIR, "labels", split), exist_ok=True)

    # labels 하위 모든 폴더 탐색
    label_subdirs = [
        d
        for d in os.listdir(LABEL_DATA_DIR)
        if os.path.isdir(os.path.join(LABEL_DATA_DIR, d))
    ]

    valid_images = []

    for video_name in label_subdirs:
        label_dir = os.path.join(LABEL_DATA_DIR, video_name)
        image_dir = os.path.join(IMG_DATA_DIR, video_name)

        if not os.path.exists(image_dir):
            print(f"⚠️ 이미지 폴더가 존재하지 않아 건너뜀: {image_dir}")
            continue

        # 라벨이 존재하는 이미지만 포함
        images = []
        for ext in IMAGE_EXTS:
            images.extend(glob(os.path.join(image_dir, f"*{ext}")))

        for img_path in images:
            base = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(label_dir, base + LABEL_EXT)
            if os.path.exists(label_path):
                valid_images.append((img_path, label_path))

    if not valid_images:
        print("❌ 유효한 이미지/라벨 쌍이 없습니다. 폴더 구조를 확인하세요.")
        return

    # 랜덤 셔플 및 분할
    random.shuffle(valid_images)
    total = len(valid_images)
    train_count = int(total * TRAIN_RATIO)
    val_count = int(total * VAL_RATIO)
    test_count = total - train_count - val_count

    print(f"총 {total}개의 유효 이미지 중: train: {train_count}, val: {val_count}, test: {test_count}")

    splits = {
        "train": valid_images[:train_count],
        "val": valid_images[train_count : train_count + val_count],
        "test": valid_images[train_count + val_count :],
    }

    # 파일 복사
    for split, pairs in splits.items():
        for img_path, label_path in pairs:
            shutil.copy(
                img_path,
                os.path.join(
                    YOLO_OUTPUT_DIR, "images", split, os.path.basename(img_path)
                ),
            )
            shutil.copy(
                label_path,
                os.path.join(
                    YOLO_OUTPUT_DIR, "labels", split, os.path.basename(label_path)
                ),
            )

    # data.yaml 작성
    yaml_path = os.path.join(YOLO_OUTPUT_DIR, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(YOLO_OUTPUT_DIR)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("test: images/test\n")
        f.write("\nnc: 1\n")
        f.write("names: ['package']\n")

    print("✅ YOLO 데이터셋 통합 변환 완료!")


if __name__ == "__main__":
    try:
        create_yolo_dataset()
    except Exception as e:
        print(f"오류 발생: {e}")
        raise
