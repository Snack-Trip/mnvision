import numpy as np

data = np.load("calibration_results/left_params.npz")
mtx = data["mtx"]

fx, fy = mtx[0, 0], mtx[1, 1]
cx, cy = mtx[0, 2], mtx[1, 2]

print("fx:", fx)
print("fy:", fy)
print("cx:", cx)
print("cy:", cy)