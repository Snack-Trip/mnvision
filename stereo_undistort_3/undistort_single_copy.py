import cv2
import numpy as np
import os

def undistort_stereo_images(left_img_path, right_img_path, calib_dir, alpha=1.0):
    """
    스테레오 이미지 한 쌍(left/right)에 대해 왜곡 보정을 수행하고,
    보정된 이미지 파일 경로를 반환합니다.
    기존 tmp 폴더가 존재하면 내부 파일을 모두 삭제 후 새 파일만 저장합니다.
    """
    # 1️⃣ 보정 파라미터 로드
    paramsL = np.load(os.path.join(calib_dir, "left_params.npz"))
    paramsR = np.load(os.path.join(calib_dir, "right_params.npz"))
    mtxL, distL = paramsL["mtx"], paramsL["dist"]
    mtxR, distR = paramsR["mtx"], paramsR["dist"]

    # 2️⃣ 이미지 로드
    left_img = cv2.imread(left_img_path)
    right_img = cv2.imread(right_img_path)
    if left_img is None or right_img is None:
        raise FileNotFoundError("입력 이미지 경로가 잘못되었습니다.")
    
    # 초점 거리 출력
    print(f"Left camera focal length (before undistortion): {mtxL[0, 0]}")
    print(f"Right camera focal length (before undistortion): {mtxR[0, 0]}")

    # 3️⃣ 왜곡 보정
    h, w = left_img.shape[:2]
    new_mtxL, roi_L = cv2.getOptimalNewCameraMatrix(mtxL, distL, (w, h), alpha, (w, h))
    new_mtxR, roi_R = cv2.getOptimalNewCameraMatrix(mtxR, distR, (w, h), alpha, (w, h))

    # 초점 거리 출력
    print(f"Left camera focal length: {new_mtxL[0, 0]}")
    print(f"Right camera focal length: {new_mtxR[0, 0]}")


    left_undistorted = cv2.undistort(left_img, mtxL, distL, None, new_mtxL)
    right_undistorted = cv2.undistort(right_img, mtxR, distR, None, new_mtxR)

    # roi crop
    x, y, w_roi, h_roi = roi_L
    left_undistorted = left_img[y:y+h_roi, x:x+w_roi]
    # x, y, w_roi, h_roi = roi_R
    right_undistorted = right_img[y:y+h_roi, x:x+w_roi]

    # size 출력
    print(f"Left undistorted image size: {left_undistorted.shape[1]}x{left_undistorted.shape[0]}")
    print(f"Right undistorted image size: {right_undistorted.shape[1]}x{right_undistorted.shape[0]}")

    # size를 1920x1080으로 맞추기
    # target_size = (1920, 1080)
    # left_undistorted = cv2.resize(left_undistorted, target_size)
    # right_undistorted = cv2.resize(right_undistorted, target_size)

    # 4️⃣ 폴더 초기화 후 저장
    temp_dir = "/abr/coss32/workspace/stereo_undistort_3/temp_inference_copy.py"
    os.makedirs(temp_dir, exist_ok=True)

    # 기존 파일 삭제
    for f in os.listdir(temp_dir):
        file_path = os.path.join(temp_dir, f)
        if os.path.isfile(file_path):
            os.remove(file_path)

    # 새 파일 저장
    left_out = os.path.join(temp_dir, f"left_{alpha:.2f}_" + os.path.basename(left_img_path))
    right_out = os.path.join(temp_dir, f"right_{alpha:.2f}_" + os.path.basename(right_img_path))
    cv2.imwrite(left_out, left_undistorted)
    cv2.imwrite(right_out, right_undistorted)

    print(f"스테레오 이미지 왜곡 보정 완료 (alpha={alpha}) → {temp_dir}")
    return left_out, right_out, new_mtxL, new_mtxR
