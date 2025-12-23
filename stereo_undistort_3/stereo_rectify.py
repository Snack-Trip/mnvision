import cv2
import numpy as np
import os

def rectify_stereo_images(left_img_path, right_img_path, calib_dir):
    # 1️⃣ 파라미터 로드
    paramsL = np.load(os.path.join(calib_dir, "left_params.npz"))
    paramsR = np.load(os.path.join(calib_dir, "right_params.npz"))
    mtxL, distL = paramsL["mtx"], paramsL["dist"]
    mtxR, distR = paramsR["mtx"], paramsR["dist"]

    # stereoCalibrate로 얻은 R, T 행렬
    stereo_params = np.load(os.path.join(calib_dir, "stereo_params.npz"))
    R, T = stereo_params["R"], stereo_params["T"]

    # 2️⃣ 이미지 로드
    imgL = cv2.imread(left_img_path)
    imgR = cv2.imread(right_img_path)
    h, w = imgL.shape[:2]

    # 3️⃣ Rectify 계산
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        mtxL, distL, mtxR, distR, (w, h), R, T, alpha=0
    )

    # 4️⃣ Rectify용 remap 생성
    mapLx, mapLy = cv2.initUndistortRectifyMap(mtxL, distL, R1, P1, (w, h), cv2.CV_32FC1)
    mapRx, mapRy = cv2.initUndistortRectifyMap(mtxR, distR, R2, P2, (w, h), cv2.CV_32FC1)

    rectL = cv2.remap(imgL, mapLx, mapLy, cv2.INTER_LINEAR)
    rectR = cv2.remap(imgR, mapRx, mapRy, cv2.INTER_LINEAR)

    temp_dir = "/abr/coss32/workspace/tmp_rectified"
    os.makedirs(temp_dir, exist_ok=True)
    left_out = os.path.join(temp_dir, os.path.basename(left_img_path))
    right_out = os.path.join(temp_dir, os.path.basename(right_img_path))

    cv2.imwrite(left_out, rectL)
    cv2.imwrite(right_out, rectR)

    print(f"스테레오 정렬 완료 → {temp_dir}")
    return left_out, right_out
