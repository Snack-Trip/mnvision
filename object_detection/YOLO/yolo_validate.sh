# ------------------------------ #
#            Validate            #
# ------------------------------ #

# yolo v5 시리즈
python yolo.py --model_name yolov5n --analysis --validate
python yolo.py --model_name yolov5s --analysis --validate
python yolo.py --model_name yolov5m --analysis --validate
python yolo.py --model_name yolov5l --analysis --validate

# yolo v5u 시리즈
python yolo.py --model_name yolov5nu --analysis --validate
python yolo.py --model_name yolov5su --analysis --validate
python yolo.py --model_name yolov5mu --analysis --validate
python yolo.py --model_name yolov5lu --analysis --validate

# yolo v8 시리즈
python yolo.py --model_name yolov8n --analysis --validate
python yolo.py --model_name yolov8s --analysis --validate
python yolo.py --model_name yolov8m --analysis --validate
python yolo.py --model_name yolov8l --analysis --validate
python yolo.py --model_name yolov8x --analysis --validate

# yolo v9 시리즈
python yolo.py --model_name yolov9t --analysis --validate
python yolo.py --model_name yolov9s --analysis --validate
python yolo.py --model_name yolov9m --analysis --validate
python yolo.py --model_name yolov9c --analysis --validate
python yolo.py --model_name yolov9e --analysis --validate

# yolo v10 시리즈
python yolo.py --model_name yolov10n --analysis --validate
python yolo.py --model_name yolov10s --analysis --validate
python yolo.py --model_name yolov10m --analysis --validate
python yolo.py --model_name yolov10l --analysis --validate
python yolo.py --model_name yolov10x --analysis --validate

# yolo v11 시리즈
python yolo.py --model_name yolov11n --analysis --validate
python yolo.py --model_name yolov11s --analysis --validate
python yolo.py --model_name yolov11m --analysis --validate
python yolo.py --model_name yolov11l --analysis --validate
python yolo.py --model_name yolov11x --analysis --validate

# ------------------------------ #
#         Final Analysis         #
# ------------------------------ #

python yolo.py --final_analysis test