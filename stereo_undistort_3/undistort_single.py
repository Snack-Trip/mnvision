import cv2
import numpy as np
import os

def mask_outside_bboxes(image, bboxes, margin=0):
    """
    image : (H, W, 3)
    bboxes: N x 4 배열, 각 bbox는 [x1, y1, x2, y2]
    margin: bbox 영역 주변으로 추가 여유 픽셀
    """
    masked = np.zeros_like(image)  # 전체를 검은색으로 초기화

    if bboxes is None or len(bboxes) == 0:
        return masked

    bboxes = np.array(bboxes)
    # bbox 전체를 감싸는 최소 영역
    x1 = np.min(bboxes[:, 0]) - margin
    y1 = np.min(bboxes[:, 1]) - margin
    x2 = np.max(bboxes[:, 2]) + margin
    y2 = np.max(bboxes[:, 3]) + margin

    # 이미지 범위 클램핑
    h, w = image.shape[:2]
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(w, int(x2))
    y2 = min(h, int(y2))

    # ROI 영역만 원본 이미지 복사
    masked[y1:y2, x1:x2] = image[y1:y2, x1:x2]

    return masked, (x1, y1, x2, y2)

def crop_all_bboxes(image, bboxes, margin=0):
    """
    image : (H, W, 3)
    bboxes: N x 4 배열, 각 bbox는 [x1, y1, x2, y2]
    margin: bbox 영역에서 추가로 확장할 여유 공간 (pixels)
    """

    # None 체크
    if bboxes is None:
        return image, None

    # numpy 배열로 변환
    bboxes = np.array(bboxes)

    # 빈 배열 체크
    if bboxes.size == 0:
        return image, None

    # 전체 bbox를 감싸는 최소/최대 좌표
    x1 = np.min(bboxes[:, 0])
    y1 = np.min(bboxes[:, 1])
    x2 = np.max(bboxes[:, 2])
    y2 = np.max(bboxes[:, 3])

    # margin 적용
    x1 -= margin
    y1 -= margin
    x2 += margin
    y2 += margin

    # 이미지 범위 클램핑
    h, w = image.shape[:2]
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(w, int(x2))
    y2 = min(h, int(y2))

    # crop
    cropped = image[y1:y2, x1:x2]

    return cropped, (x1, y1, x2, y2)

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

    # 3️⃣ 왜곡 보정
    h, w = left_img.shape[:2]
    new_mtxL, roiL = cv2.getOptimalNewCameraMatrix(mtxL, distL, (w, h), alpha, (w, h))
    new_mtxR, roiR = cv2.getOptimalNewCameraMatrix(mtxR, distR, (w, h), alpha, (w, h))

    left_undistorted = cv2.undistort(left_img, mtxL, distL, None, new_mtxL)
    right_undistorted = cv2.undistort(right_img, mtxR, distR, None, new_mtxR)

    print("left undistorted shape:", left_undistorted.shape)
    print("right undistorted shape:", right_undistorted.shape)


    # roi crop
    # xL, yL, wL, hL = roiL
    # xR, yR, wR, hR = roiL
    # left_undistorted = left_undistorted[yL:yL+hL, xL:xL+wL]
    # right_undistorted = right_undistorted[yR:yR+hR, xR:xR+wR]

    # 4️⃣ 폴더 초기화 후 저장
    temp_dir = "/abr/coss32/workspace/stereo_undistort_3/temp"
    os.makedirs(temp_dir, exist_ok=True)

    # 기존 파일 삭제
    for f in os.listdir(temp_dir):
        file_path = os.path.join(temp_dir, f)
        if os.path.isfile(file_path):
            os.remove(file_path)

    left_out = os.path.join(temp_dir, f"left_{alpha:.2f}_" + os.path.basename(left_img_path))
    right_out = os.path.join(temp_dir, f"right_{alpha:.2f}_" + os.path.basename(right_img_path))

    print("left_out:", left_out)
    print("right_out:", right_out)

    # 새 파일 저장
    left_out = os.path.join(temp_dir, f"left_{alpha:.2f}_" + os.path.basename(left_img_path))
    right_out = os.path.join(temp_dir, f"right_{alpha:.2f}_" + os.path.basename(right_img_path))
    #cv2.imwrite(left_out, left_undistorted)
    #cv2.imwrite(right_out, right_undistorted)

    okL = cv2.imwrite(left_out, left_undistorted)
    okR = cv2.imwrite(right_out, right_undistorted)
    print("save ok:", okL, okR)


    print(f"스테레오 이미지 왜곡 보정 완료 (alpha={alpha}) → {temp_dir}")
    return left_out, right_out
