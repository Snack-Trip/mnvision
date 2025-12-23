# ------------------------------ #
#            Training            #
# ------------------------------ #

# yolo v5 시리즈
python yolo.py --model_name yolov5n --epochs 200 --training
python yolo.py --model_name yolov5s --epochs 200 --training
python yolo.py --model_name yolov5m --epochs 200 --training
python yolo.py --model_name yolov5l --epochs 200 --training

# yolo v5u 시리즈
python yolo.py --model_name yolov5nu --epochs 200 --training
python yolo.py --model_name yolov5su --epochs 200 --training
python yolo.py --model_name yolov5mu --epochs 200 --training
python yolo.py --model_name yolov5lu --epochs 200 --training

# yolo v8 시리즈
python yolo.py --model_name yolov8n --epochs 200 --training
python yolo.py --model_name yolov8s --epochs 200 --training
python yolo.py --model_name yolov8m --epochs 200 --training
python yolo.py --model_name yolov8l --epochs 200 --training
python yolo.py --model_name yolov8x --epochs 200 --training

# yolo v9 시리즈
python yolo.py --model_name yolov9t --epochs 200 --training
python yolo.py --model_name yolov9s --epochs 200 --training
python yolo.py --model_name yolov9m --epochs 200 --training
python yolo.py --model_name yolov9c --epochs 200 --training
python yolo.py --model_name yolov9e --epochs 200 --training

# yolo v10 시리즈
python yolo.py --model_name yolov10n --epochs 200 --training
python yolo.py --model_name yolov10s --epochs 200 --training
python yolo.py --model_name yolov10m --epochs 200 --training
python yolo.py --model_name yolov10l --epochs 200 --training
python yolo.py --model_name yolov10x --epochs 200 --training

# yolo v11 시리즈
python yolo.py --model_name yolov11n --epochs 200 --training
python yolo.py --model_name yolov11s --epochs 200 --training
python yolo.py --model_name yolov11m --epochs 200 --training
python yolo.py --model_name yolov11l --epochs 200 --training
python yolo.py --model_name yolov11x --epochs 200 --training

# ------------------------------ #
#         Final Analysis         #
# ------------------------------ #

python yolo.py --final_analysis train