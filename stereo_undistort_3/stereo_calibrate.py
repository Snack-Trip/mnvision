import cv2
import numpy as np
import os
from glob import glob

# 기본 설정
pattern_size = (29, 19)
square_size = 16.0  # mm 단위
calib_dir = "/abr/coss32/workspace/stereo_undistort_3/calibration_results"

# 좌우 파라미터 로드
paramsL = np.load(os.path.join(calib_dir, "left_params.npz"))
paramsR = np.load(os.path.join(calib_dir, "right_params.npz"))
mtxL, distL = paramsL["mtx"], paramsL["dist"]
mtxR, distR = paramsR["mtx"], paramsR["dist"]

# 코너 데이터 로드 (좌우가 같은 objpoints를 공유함)
objpoints = np.load(os.path.join(calib_dir, "objpoints.npy"), allow_pickle=True)
imgpointsL = np.load(os.path.join(calib_dir, "imgpointsL.npy"), allow_pickle=True)
imgpointsR = np.load(os.path.join(calib_dir, "imgpointsR.npy"), allow_pickle=True)

# stereoCalibrate 수행
print("스테레오 보정(stereoCalibrate) 중...")
flags = cv2.CALIB_FIX_INTRINSIC
ret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints.tolist(), imgpointsL.tolist(), imgpointsR.tolist(),
    mtxL, distL, mtxR, distR, (1920, 1080), flags=flags
)
print(f"✅ RMS error = {ret:.4f}")

# 결과 저장
np.savez(os.path.join(calib_dir, "stereo_params.npz"), R=R, T=T, E=E, F=F)
print("stereo_params.npz 저장 완료.")
