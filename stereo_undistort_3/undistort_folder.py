import cv2
import numpy as np
import os
from tqdm import tqdm

def undistort_stereo_images(left_img_path, right_img_path, calib_dir, output_dir):
    """스테레오 이미지 한 쌍(left/right)을 왜곡 보정 후 저장"""
    # 1️⃣ 보정 파라미터 로드
    paramsL = np.load(os.path.join(calib_dir, "left_params.npz"))
    paramsR = np.load(os.path.join(calib_dir, "right_params.npz"))
    mtxL, distL = paramsL["mtx"], paramsL["dist"]
    mtxR, distR = paramsR["mtx"], paramsR["dist"]

    # 2️⃣ 이미지 로드
    left_img = cv2.imread(left_img_path)
    right_img = cv2.imread(right_img_path)
    if left_img is None or right_img is None:
        raise FileNotFoundError(f"이미지 로드 실패: {left_img_path} 또는 {right_img_path}")

    # 3️⃣ 왜곡 보정
    h, w = left_img.shape[:2]
    new_mtxL, _ = cv2.getOptimalNewCameraMatrix(mtxL, distL, (w, h), 1, (w, h))
    new_mtxR, _ = cv2.getOptimalNewCameraMatrix(mtxR, distR, (w, h), 1, (w, h))

    left_undistorted = cv2.undistort(left_img, mtxL, distL, None, new_mtxL)
    right_undistorted = cv2.undistort(right_img, mtxR, distR, None, new_mtxR)

    # # 4️⃣ 결과 저장
    # os.makedirs(os.path.join(output_dir, "left"), exist_ok=True)
    # os.makedirs(os.path.join(output_dir, "right"), exist_ok=True)

    # left_out = os.path.join(output_dir, "left", os.path.basename(left_img_path))
    # right_out = os.path.join(output_dir, "right", os.path.basename(right_img_path))
    
    # ✅ dataset 이름 추출
    dataset_name = os.path.basename(os.path.dirname(left_img_path))

    # ✅ 하위 폴더 생성 (left/right별 dataset 폴더)
    left_dir = os.path.join(output_dir, "left", dataset_name)
    right_dir = os.path.join(output_dir, "right", dataset_name)
    os.makedirs(left_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)

    # ✅ 결과 파일 경로
    left_out = os.path.join(left_dir, os.path.basename(left_img_path))
    right_out = os.path.join(right_dir, os.path.basename(right_img_path))


    cv2.imwrite(left_out, left_undistorted)
    cv2.imwrite(right_out, right_undistorted)

    return left_out, right_out


def undistort_folder(left_dir, right_dir, calib_dir, output_dir):
    """
    left_dir의 이미지 이름을 기준으로, right_dir에서 같은 이름을 찾아
    스테레오 왜곡 보정을 수행한다.
    """
    left_images = sorted([f for f in os.listdir(left_dir) if f.endswith(".png")])
    print(f"총 {len(left_images)}개의 left 이미지 처리 시작")

    for filename in tqdm(left_images):
        left_path = os.path.join(left_dir, filename)
        right_path = os.path.join(right_dir, filename)

        if not os.path.exists(right_path):
            print(f"[경고] right 이미지 없음: {filename}")
            continue

        try:
            undistort_stereo_images(left_path, right_path, calib_dir, output_dir)
        except Exception as e:
            print(f"[오류] {filename}: {e}")

    print(f"\n✅ 모든 이미지 보정 완료 → {output_dir}")


if __name__ == "__main__":
    left_dir = "/abr/coss32/workspace/dataset/layer_dataset/images/3x3x3_random"
    right_dir = "/abr/coss32/workspace/dataset/extracted_images/right/3x3x3_random"
    calib_dir = "/abr/coss32/workspace/stereo_undistort_3/calibration_results"
    output_dir = "/abr/coss32/workspace/dataset/layer_dataset/undistorted_images_ver2"

    undistort_folder(left_dir, right_dir, calib_dir, output_dir)
