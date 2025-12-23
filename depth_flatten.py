import numpy as np

def flatten_bbox_depths(depth_map, bbox_array):
    new_map = depth_map.copy()
    for bbox in bbox_array:
        # 앞의 4개 값만 사용 (x1, y1, x2, y2)
        x1, y1, x2, y2 = map(int, bbox[:4])
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, depth_map.shape[1]), min(y2, depth_map.shape[0])

        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue

        roi = new_map[y1:y2, x1:x2]
        valid = roi[np.isfinite(roi) & (roi > 0)]
        if len(valid) == 0:
            continue

        # 이상치 제거 (IQR 방식)
        q1, q3 = np.percentile(valid, [25, 75])
        iqr = q3 - q1
        clean = valid[(valid >= q1 - 1.5*iqr) & (valid <= q3 + 1.5*iqr)]
        if len(clean) == 0:
            continue

        # 대표값: 가장 깊은 값
        rep = np.max(clean)
        new_map[y1:y2, x1:x2] = rep

    return new_map
