#!/usr/bin/env bash
# conda activate main
# python validate_inference.py --method center --depth_model defom --use_undistortion --use_flatten --alpha 0.0
# python validate_inference.py --method center --depth_model defom --use_undistortion --use_flatten --alpha 0.5
# python validate_inference.py --method center --depth_model defom --use_undistortion --use_flatten --alpha 1.0

# python validate_inference.py --method center --depth_model sgbm --use_undistortion --use_flatten --alpha 0.0
# python validate_inference.py --method center --depth_model sgbm --use_undistortion --use_flatten --alpha 0.5
# python validate_inference.py --method center --depth_model sgbm --use_undistortion --use_flatten --alpha 1.0

# python validate_inference.py --method center --depth_model mocha --use_undistortion --use_flatten --alpha 0.0
# python validate_inference.py --method center --depth_model mocha --use_undistortion --use_flatten --alpha 0.5
# python validate_inference.py --method center --depth_model mocha --use_undistortion --use_flatten --alpha 1.0

# python validate_inference.py --method center --depth_model stereobm --use_undistortion --use_flatten --alpha 0.0
# python validate_inference.py --method center --depth_model stereobm --use_undistortion --use_flatten --alpha 0.5
# python validate_inference.py --method center --depth_model stereobm --use_undistortion --use_flatten --alpha 1.0


# conda activate selective-stereo
# python validate_inference.py --method center --depth_model selective --use_undistortion --use_flatten --alpha 0.0
# python validate_inference.py --method center --depth_model selective --use_undistortion --use_flatten --alpha 0.5
# python validate_inference.py --method center --depth_model selective --use_undistortion --use_flatten --alpha 1.0

python  validate_inference.py --method center --depth_model defom --use_undistortion --use_flatten --calib_dir_num 3
python  validate_inference.py --method center --depth_model defom --use_undistortion --use_flatten --calib_dir_num 4
