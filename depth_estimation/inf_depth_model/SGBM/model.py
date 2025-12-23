import cv2
import numpy as np
from pathlib import Path
import glob
import os
import argparse
import time


def depth_estimation(args=None, output_dir="./demo-output", run_name="sgbm_run"):
    detect_start = time.time()

    # ------------------------------
    # Default arguments
    # ------------------------------
    defaults = dict(
        save_numpy=True,
        left_imgs="./demo/*_left.png",
        right_imgs="./demo/*_right.png",
        output_directory=f"{output_dir}/{run_name}/disparity_map",
        baseline="60",
        no_img_save=False,
    )

    if args is None:
        args = argparse.Namespace()
    merged = {**defaults, **vars(args)}
    args = argparse.Namespace(**merged)

    # ------------------------------
    # Prepare paths
    # ------------------------------
    left_paths = sorted(glob.glob(args.left_imgs))
    right_paths = sorted(glob.glob(args.right_imgs))

    if len(left_paths) == 0 or len(right_paths) == 0:
        # Try single files if not found
        if Path(args.left_imgs).exists() and Path(args.right_imgs).exists():
            left_paths = [args.left_imgs]
            right_paths = [args.right_imgs]
        else:
            raise FileNotFoundError("No input images found for the given left/right patterns or paths")

    # Allow single-left or single-right broadcast
    if len(left_paths) != len(right_paths):
        if len(left_paths) == 1 and len(right_paths) > 1:
            left_paths = left_paths * len(right_paths)
        elif len(right_paths) == 1 and len(left_paths) > 1:
            right_paths = right_paths * len(left_paths)
        else:
            raise ValueError("Number of left and right images must match, or one side must be a single image")

    out_dir = Path(args.output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------
    # Create SGBM model
    # ------------------------------
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=16 * 12,  # disparity search range
        blockSize=5,
        P1=8 * 3 * 5 ** 2,
        P2=32 * 3 * 5 ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=5,
        speckleWindowSize=50,
        speckleRange=16,
    )

    print(f"Found {len(left_paths)} image pairs. Saving to {out_dir}/")

    # ------------------------------
    # Run disparity computation
    # ------------------------------
    for left_p, right_p in zip(left_paths, right_paths):
        imgL = cv2.imread(left_p, cv2.IMREAD_GRAYSCALE)
        imgR = cv2.imread(right_p, cv2.IMREAD_GRAYSCALE)

        if imgL is None or imgR is None:
            print(f"Warning: failed to read {left_p} or {right_p}, skipping")
            continue

        disparity = stereo.compute(imgL, imgR).astype(np.float32)
        disparity /= 16.0  # convert fixed-point to float

        # normalize for visualization
        disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
        disp_vis_u8 = np.uint8(disp_vis)
        disp_color = cv2.applyColorMap(disp_vis_u8, cv2.COLORMAP_JET)

        file_stem = f"sgbm_{ Path(left_p).stem.rsplit('.', 1)[0]}"

        # Save visualization
        if not args.no_img_save:
            color_out = out_dir / f"{file_stem}.png"
            cv2.imwrite(str(color_out), disp_color)

        # Save disparity array
        if args.save_numpy:
            npy_out = out_dir / f"{file_stem}.npy"
            np.save(str(npy_out), disparity)

        print(f"Saved: {file_stem}")

    detect_end = time.time()
    total_time = detect_end - detect_start
    return disparity, total_time


# ------------------------------
# Optional: Standalone test run
# ------------------------------
if __name__ == "__main__":
    class EmptyArgs:
        pass

    depth_estimation(EmptyArgs(), output_dir="./demo-output", run_name="test_sgbm")
