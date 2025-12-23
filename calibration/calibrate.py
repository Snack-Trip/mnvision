import cv2
import numpy as np
import glob
import os
print(cv2.__version__)
print(hasattr(cv2.aruco, 'interpolateCornersCharuco'))
# =====================================================================
# 설정
# =====================================================================

root = "/abr/coss32/workspace/calibration/60mm"

# 패턴 구성 정의
configs = [
    {
        "path": "11x17_CheckBoard",
        "type": "checker",
        "pattern": (10, 16),  # 내부 코너 (11x17 → 10x16)
        "square": 1.0
    },
    # {
    #     "path": "14X9_CharucoBoard",
    #     "type": "charuco",
    #     "square": 1.0,
    #     "aruco_dict": cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    #     "n_cols": 14,
    #     "n_rows": 9,
    #     "board": cv2.aruco.CharucoBoard(
    #         (14, 9),  # 내부 체스보드
    #         1.0,      # square length
    #         0.8,      # marker length
    #         cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    #     )
    # },
    {
        "path": "30x20_checkerBoard",
        "type": "checker",
        "pattern": (29, 19),  # 내부 코너 (30x20 → 29x19)
        "square": 1.0
    }
]

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY

objpoints = []
imgpoints_left = []
imgpoints_right = []


# =====================================================================
# 패턴 처리 루프
# =====================================================================

for cfg in configs:
    folder = os.path.join(root, cfg["path"])

    left_dir = os.path.join(folder, "left")
    right_dir = os.path.join(folder, "right")

    print(f"\n=== Processing {folder} ===")

    left_images = sorted(glob.glob(os.path.join(left_dir, "*.*")))
    right_images = sorted(glob.glob(os.path.join(right_dir, "*.*")))

    for l_path, r_path in zip(left_images, right_images):
        imgL = cv2.imread(l_path)
        imgR = cv2.imread(r_path)

        grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
        grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

        # ---------------------------------------------------------
        # Checkerboard
        # ---------------------------------------------------------
        if cfg["type"] == "checker":
            pattern = cfg["pattern"]

            retL, cornersL = cv2.findChessboardCornersSB(grayL, pattern, flags=flags)
            retR, cornersR = cv2.findChessboardCornersSB(grayR, pattern, flags=flags)

            if retL and retR:
                objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
                objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
                objp *= cfg["square"]

                cornersL = cv2.cornerSubPix(grayL, cornersL, (11,11), (-1,-1), criteria)
                cornersR = cv2.cornerSubPix(grayR, cornersR, (11,11), (-1,-1), criteria)

                objpoints.append(objp)
                imgpoints_left.append(cornersL)
                imgpoints_right.append(cornersR)

                print(f"[Checker OK] {l_path}")
            else:
                print(f"[Checker FAIL] {l_path}")


        # ---------------------------------------------------------
        # ChArUco
        # ---------------------------------------------------------
        elif cfg["type"] == "charuco":
            board = cfg["board"]
            aruco_dict = cfg["aruco_dict"]
            n_cols = cfg["n_cols"]
            n_rows = cfg["n_rows"]
            square_length = cfg["square"]

            charucoDetector = cv2.aruco.ArucoDetector(aruco_dict)

            ml, idsL, _ = charucoDetector.detectMarkers(grayL)
            mr, idsR, _ = charucoDetector.detectMarkers(grayR)

            

            if idsL is not None and idsR is not None:
                retvalL, charucoL, charucoIdsL = cv2.aruco.interpolateCornersCharuco(ml, idsL, grayL, board)
                retvalR, charucoR, charucoIdsR = cv2.aruco.interpolateCornersCharuco(mr, idsR, grayR, board)

                if charucoL is not None and charucoR is not None and len(charucoL) == len(charucoR) and len(charucoL) > 4:
                    
                    # objpoints 직접 생성
                    objp = np.zeros((len(charucoIdsL), 3), dtype=np.float32)
                    # Charuco board의 squareLength 단위로 좌표 계산
                    for i, cid in enumerate(charucoIdsL):
                        row = cid // n_cols
                        col = cid % n_cols
                        objp[i, 0] = col * square_length
                        objp[i, 1] = row * square_length
                        objp[i, 2] = 0.0  # Z=0 평면

                    # 저장
                    objpoints.append(objp)
                    imgpoints_left.append(charucoL)
                    imgpoints_right.append(charucoR)

                    print("[ChArUco OK]")
                else:
                    print("[ChArUco FAIL]")
            else:
                print("[ChArUco DETECT FAIL]")


# =====================================================================
# 단일 카메라 보정
# =====================================================================

print("\n=== Calibrating Left Camera ===")
retL, K_left, dist_left, _, _ = cv2.calibrateCamera(
    objpoints, imgpoints_left, grayL.shape[::-1], None, None)

print("\n=== Calibrating Right Camera ===")
retR, K_right, dist_right, _, _ = cv2.calibrateCamera(
    objpoints, imgpoints_right, grayR.shape[::-1], None, None)


# =====================================================================
# 스테레오 보정
# =====================================================================

print("\n=== Stereo Calibration ===")

flags = cv2.CALIB_FIX_INTRINSIC
criteria_stereo = (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-6)

retval, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_left, imgpoints_right,
    K_left, dist_left, K_right, dist_right,
    grayL.shape[::-1],
    criteria=criteria_stereo,
    flags=flags
)


# =====================================================================
# Rectification
# =====================================================================

R1, R2, P1, P2, Q, *_ = cv2.stereoRectify(
    K_left, dist_left, K_right, dist_right,
    grayL.shape[::-1], R, T, alpha=0
)

left_map1, left_map2 = cv2.initUndistortRectifyMap(
    K_left, dist_left, R1, P1, grayL.shape[::-1], cv2.CV_16SC2
)
right_map1, right_map2 = cv2.initUndistortRectifyMap(
    K_right, dist_right, R2, P2, grayR.shape[::-1], cv2.CV_16SC2
)


# =====================================================================
# 좌/우 카메라 개별 npz 저장
# =====================================================================

left_output_path = os.path.join(root, "left_params.npz")
right_output_path = os.path.join(root, "right_params.npz")

# Left camera
np.savez(
    left_output_path,
    mtx=K_left,
    dist=dist_left,
    R1=R1,
    P1=P1,
    map1=left_map1,
    map2=left_map2
)

# Right camera
np.savez(
    right_output_path,
    mtx=K_right,
    dist=dist_right,
    R2=R2,
    P2=P2,
    map1=right_map1,
    map2=right_map2
)

# print mtx
print("Left Camera Matrix:\n", K_left)
print("Right Camera Matrix:\n", K_right)

print(f"Saved left camera params → {left_output_path}")
print(f"Saved right camera params → {right_output_path}")

