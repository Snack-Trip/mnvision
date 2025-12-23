import cv2
import numpy as np

# left_path = "../../datasets/Test1/Stereo1_1L (1).jpg"
# right_path = "../../datasets/Test1/Stereo1_1R (1).jpg"

# left_path = "../../datasets/Test2/Stereo1_1L (527).jpg"
# right_path = "../../datasets/Test2/Stereo1_1R (527).jpg"

# left_path = "../../datasets/Test3/Stereo1_1L (794).jpg"
# right_path = "../../datasets/Test3/Stereo1_1R (794).jpg"

left_path = "../../datasets/Test4/Stereo1_2L (1).jpg"
right_path = "../../datasets/Test4/Stereo1_2R (1).jpg"


L = cv2.imread(left_path,  cv2.IMREAD_GRAYSCALE)
R = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)

left_matcher = cv2.StereoBM_create(
    numDisparities = 16 * 2, 
    blockSize = 5
)

right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)

dispL = left_matcher.compute(L, R)
dispR = right_matcher.compute(R, L)

wls = cv2.ximgproc.createDisparityWLSFilter(matcher_left=left_matcher)
wls.setLambda(8000)
wls.setSigmaColor(1.2)

filtered = wls.filter(dispL, L, disparity_map_right=dispR)

disp8 = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
disp_color = cv2.applyColorMap(disp8, cv2.COLORMAP_JET)

cv2.imwrite("depth_gray(4).png", disp8)
cv2.imwrite("depth_color(4).png", disp_color)
