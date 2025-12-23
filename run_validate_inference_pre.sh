#!/usr/bin/env bash

# defom
python validate_inference.py --verbose --method distribution --depth_model defom --use_pre_bbox --use_pre_disp --use_flatten
python validate_inference.py --verbose --method center --depth_model defom --use_pre_bbox --use_pre_disp --use_flatten

# mocha
python validate_inference.py --verbose --method distribution --depth_model mocha --use_pre_bbox --use_pre_disp --use_flatten
python validate_inference.py --verbose --method center --depth_model mocha --use_pre_bbox --use_pre_disp --use_flatten

# selective
python validate_inference.py --verbose --method distribution --depth_model selective --use_pre_bbox --use_pre_disp --use_flatten
python validate_inference.py --verbose --method center --depth_model selective --use_pre_bbox --use_pre_disp --use_flatten

# sgbm
python validate_inference.py --verbose --method distribution --depth_model sgbm --use_pre_bbox --use_pre_disp --use_flatten
python validate_inference.py --verbose --method center --depth_model sgbm --use_pre_bbox --use_pre_disp --use_flatten

# stereobm
python validate_inference.py --verbose --method distribution --depth_model stereobm --use_pre_bbox --use_pre_disp --use_flatten
python validate_inference.py --verbose --method center --depth_model stereobm --use_pre_bbox --use_pre_disp --use_flatten

