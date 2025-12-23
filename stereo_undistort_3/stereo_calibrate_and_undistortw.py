import cv2
import numpy as np
import os
from glob import glob

# ===============================================
# 1️⃣ 기본 설정
# ===============================================
pattern_size = (10, 16)   # 내부 코너 수 (11x17 체커보드)
square_size = 16.0        # mm 단위 (calib.io에서 명시됨)
save_root = "calibration_results"
os.makedirs(save_root, exist_ok=True)

# ===============================================
# 🔧 함수 정의
# ===============================================
def run_calibration(left_dir, right_dir, square_size):
    save_dir = os.path.join(save_root, os.path.basename(os.path.dirname(left_dir)))
    os.makedirs(save_dir, exist_ok=True)

    # 2️⃣ 이미지 쌍 자동 탐색
    left_images = sorted(glob(os.path.join(left_dir, "*.jpg")))
    right_images = sorted(glob(os.path.join(right_dir, "*.jpg")))

    if len(left_images) != len(right_images):
        raise ValueError(f"좌({len(left_images)}) / 우({len(right_images)}) 이미지 개수가 다릅니다.")
    stereo_pairs = list(zip(left_images, right_images))
    print(f"\n=== {os.path.basename(os.path.dirname(left_dir))} 기준 총 {len(stereo_pairs)} 쌍의 이미지 로드 완료 ===")

    # 3️⃣ 체커보드 3D 좌표 생성
    objp = np.zeros((np.prod(pattern_size), 3), np.float32)
    objp[:, :2] = np.indices(pattern_size).T.reshape(-1, 2)
    objp *= square_size

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY

    all_objpoints, all_imgpoints_L, all_imgpoints_R = [], [], []

    # 4️⃣ 코너 검출
    for left_img, right_img in stereo_pairs:
        imgL = cv2.imread(left_img)
        imgR = cv2.imread(right_img)
        if imgL is None or imgR is None:
            print(f"❌ 이미지 로드 실패: {left_img}, {right_img}")
            continue

        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

        retL, cornersL = cv2.findChessboardCornersSB(grayL, pattern_size, flags)
        retR, cornersR = cv2.findChessboardCornersSB(grayR, pattern_size, flags)

        if retL and retR:
            print(f"✅ 코너 검출 성공: {os.path.basename(left_img)}, {os.path.basename(right_img)}")
            cornersL = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)
            cornersR = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)

            all_objpoints.append(objp)
            all_imgpoints_L.append(cornersL)
            all_imgpoints_R.append(cornersR)

            cv2.imwrite(os.path.join(save_dir, f"corners_{os.path.basename(left_img)}"),
                        cv2.drawChessboardCorners(imgL.copy(), pattern_size, cornersL, True))
            cv2.imwrite(os.path.join(save_dir, f"corners_{os.path.basename(right_img)}"),
                        cv2.drawChessboardCorners(imgR.copy(), pattern_size, cornersR, True))
        else:
            print(f"⚠️ 코너 검출 실패: {os.path.basename(left_img)}, {os.path.basename(right_img)}")

    # 5️⃣ 카메라별 보정
    def calibrate_single_camera(imgpoints, objpoints, img_shape, tag):
        if not imgpoints:
            print(f"❌ {tag} 카메라에 유효한 코너 데이터가 없습니다.")
            return None, None
        print(f"\n📷 {tag} 카메라 보정 중...")
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, img_shape[::-1], None, None
        )
        print(f"✅ {tag} 카메라 보정 완료 (RMS error={ret:.4f})")
        np.savez(os.path.join(save_dir, f"{tag}_params.npz"), mtx=mtx, dist=dist)
        return mtx, dist

    img_sample = cv2.imread(left_images[0])
    gray_shape = cv2.cvtColor(img_sample, cv2.COLOR_BGR2GRAY).shape

    calibrate_single_camera(all_imgpoints_L, all_objpoints, gray_shape, "left")
    calibrate_single_camera(all_imgpoints_R, all_objpoints, gray_shape, "right")

    print(f"\n✅ {os.path.basename(os.path.dirname(left_dir))} calibration 완료 → {save_dir}")

# ===============================================
# 🚀 실행 루프
# ===============================================
for baseline in ["60mm", "150mm", "300mm"]:
    left_dir = f"data/left/{baseline}"
    right_dir = f"data/right/{baseline}"
    run_calibration(left_dir, right_dir, square_size=16.0)

print("\n🎯 모든 baseline에 대한 calibration 완료")
