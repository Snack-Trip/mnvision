import os
import argparse
from ultralytics import YOLO, settings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 경로 설정
base_dir = "/abr/coss32/workspace"
yolo_model_dir = f"{base_dir}/object_detection/YOLO/yolo_model"  # 모델 가중치 저장
yolo_output_dir = f"{base_dir}/object_detection/YOLO/yolo_output"  # 학습/추론 결과 저장
data_yaml = f"{base_dir}/dataset/yolo_dataset/data.yaml" # 데이터셋 경로


def train_model(model_name, epochs):
    # 모델 로드
    model_path = os.path.join(yolo_model_dir, f"{model_name}.pt")
    model = YOLO(model_path)

    # 모델별 결과 폴더 생성
    model_output_dir = os.path.join(yolo_output_dir, model_name)
    train_output_dir = os.path.join(model_output_dir, "train")

    os.makedirs(train_output_dir, exist_ok=True)

    # 모델 학습
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        project=train_output_dir,
        name="results",
        exist_ok=True,
        device=0,
        workers=2,
        patience=20,
        cache='ram',
        batch=32,
    )

def plot_yolo_learning_curves(model_name):
    """
    YOLO 학습 과정의 손실 및 mAP 곡선 그래프를 생성
    """
    csv_path = f"{yolo_output_dir}/{model_name}/train/results/results.csv"
    save_dir = f"{yolo_output_dir}/{model_name}/analysis"

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "learning_curves.png")

    df = pd.read_csv(csv_path, sep=r',\s*', engine='python', skipinitialspace=True)
    epochs = df['epoch']

    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, df['train/box_loss'], label='Train Box Loss', linestyle='--')
    plt.plot(epochs, df['val/box_loss'], label='Val Box Loss', color='red')
    plt.plot(epochs, df['train/cls_loss'], label='Train Cls Loss', linestyle='--')
    plt.plot(epochs, df['val/cls_loss'], label='Val Cls Loss', color='green')
    plt.title('Loss Curves (Train vs. Validation)', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Loss Value')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, df['metrics/mAP50(B)'], label='mAP@0.5', color='blue')
    plt.plot(epochs, df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', color='orange')
    plt.plot(epochs, df['metrics/precision(B)'], label='Precision', linestyle=':')
    plt.plot(epochs, df['metrics/recall(B)'], label='Recall', linestyle=':')
    plt.title('mAP and PR Curves', fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel('Metric Value')
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def save_train_best_model_metrics(model_name):
    """
    전체 epoch들 중 가장 높은 mAP50-95(B)를 기록한 epoch의 성능을 저장
    """
    result_csv_path = f"{yolo_output_dir}/{model_name}/train/results/results.csv"
    save_dir = f"{yolo_output_dir}/{model_name}/analysis"

    os.makedirs(save_dir, exist_ok=True)
    txt_path = os.path.join(save_dir, "best_model_metrics.txt")
    csv_path = os.path.join(save_dir, "best_model_metrics.csv")

    df = pd.read_csv(result_csv_path, sep=r',\s*', engine='python', skipinitialspace=True)
    best_row = df.loc[df['metrics/mAP50-95(B)'].idxmax()]

    metrics = {
        "model": model_name,
        "best_epoch": int(best_row['epoch']),
        "mAP50-95(B)": best_row['metrics/mAP50-95(B)'],
        "mAP50(B)": best_row['metrics/mAP50(B)'],
        "precision(B)": best_row['metrics/precision(B)'],
        "recall(B)": best_row['metrics/recall(B)'],
        "val_box_loss": best_row['val/box_loss'],
        "val_cls_loss": best_row['val/cls_loss'],
    }

    # 텍스트 저장
    with open(txt_path, "w") as f:
        f.write("--- 학습 성능 요약 ---\n\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

    # CSV 저장
    pd.DataFrame([metrics]).to_csv(csv_path, index=False)


def validate_model(model_name, conf=0.25):    
    model_output_dir = os.path.join(yolo_output_dir, model_name)
    train_output_dir = os.path.join(model_output_dir, "train")
    val_output_dir = os.path.join(model_output_dir, "test") 

    os.makedirs(val_output_dir, exist_ok=True)
    
    best_model_path = os.path.join(train_output_dir, "results", "weights", "best.pt")
    best_model = YOLO(best_model_path)   
    
    metrics = best_model.val(
        data=data_yaml,
        conf=conf,
        project=val_output_dir,
        # name=run_name,
        split="test",
        device=0,
        exist_ok=True,
        batch=32,
    )
    save_validate_model_metrics(model_name, metrics)

def save_validate_model_metrics(model_name, metrics):
    model_output_dir = os.path.join(yolo_output_dir, model_name)
    val_output_dir = os.path.join(model_output_dir, "analysis")

    os.makedirs(val_output_dir, exist_ok=True)
    
    txt_path = os.path.join(val_output_dir, "validation_metrics_test_set.txt")
    csv_path = os.path.join(val_output_dir, "validation_metrics_test_set.csv")

    P = np.array(metrics.box.p).mean() if metrics.box.p is not None and len(metrics.box.p) > 0 else 0.0
    R = np.array(metrics.box.r).mean() if metrics.box.r is not None and len(metrics.box.r) > 0 else 0.0
    
    f1_score = 2 * (P * R) / (P + R) if (P + R) > 0 else 0.0

    metrics_data = {
        "model": model_name,
        "mAP50-95": metrics.box.map,
        "mAP50": metrics.box.map50,
        "Mean Precision": P,
        "Mean Recall": R,
        "F1-Score": f1_score
    }

    # 텍스트 저장
    with open(txt_path, "w") as f:
        f.write("--- 검증 성능 요약 ---\n\n")
        for k, v in metrics_data.items():
            f.write(f"{k}: {v}\n")

    # CSV 저장
    pd.DataFrame([metrics_data]).to_csv(csv_path, index=False)


def predict_model(model_name):
    model_output_dir = os.path.join(yolo_output_dir, model_name)
    train_output_dir = os.path.join(model_output_dir, "train")
    predict_output_dir = os.path.join(model_output_dir, "predict")

    os.makedirs(predict_output_dir, exist_ok=True)

    # 학습된 best.pt 로드
    best_model_path = os.path.join(train_output_dir, "results", "weights", "best.pt")
    best_model = YOLO(best_model_path)

    # 테스트
    test_source = f"{base_dir}/dataset/yolo_dataset/images/test"
    best_model.predict(
        source=test_source,
        project=predict_output_dir,
        name="results_best",
        exist_ok=True,
        save_txt=True,
        save=True,
        device=0
    )


def aggregate_all_model_metrics(final_analysis):
    """
    모든 모델의 성능 결과를 모아 요약
    """
    analysis_root = os.path.join(yolo_output_dir, "analysis")
    os.makedirs(analysis_root, exist_ok=True)

    if final_analysis == "train":
        csv_file_name = "best_model_metrics.csv"
        output_csv_file_name = "summary_all_best_models.csv"
        output_txt_file_name = "best_model_train.txt"
        target_score = 'mAP50-95(B)'

    elif final_analysis == "validate":
        csv_file_name = "validation_metrics.csv"
        output_csv_file_name = "summary_all_validated_models.csv"
        target_score = 'mAP50-95'
        output_txt_file_name = "best_model_validate.txt"
    
    elif final_analysis == "test":
        csv_file_name = "validation_metrics_test_set.csv"
        output_csv_file_name = "summary_all_validated_models_test_set.csv"
        target_score = 'mAP50-95'
        output_txt_file_name = "best_model_validate_test_set.txt"

    summary_list = []
    for model_dir in os.listdir(yolo_output_dir):
        model_analysis_path = os.path.join(yolo_output_dir, model_dir, "analysis", csv_file_name)
        if os.path.exists(model_analysis_path):
            df = pd.read_csv(model_analysis_path)
            summary_list.append(df)

    if not summary_list:
        print(f"⚠️ 요약할 {csv_file_name} 파일이 없습니다.")
        return

    summary_df = pd.concat(summary_list, ignore_index=True)
    summary_csv_path = os.path.join(analysis_root, output_csv_file_name)
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"✅ 전체 모델 요약 저장 완료: {summary_csv_path}")

    # 점수 기준 내림차순 정렬
    sorted_df = summary_df.sort_values(by=target_score, ascending=False).reset_index(drop=True)

    # 서로 다른 점수 기준 상위 5개
    unique_scores = sorted_df[target_score].unique()[:5]
    top5_df = sorted_df[sorted_df[target_score].isin(unique_scores)].copy()

    # 순위 매기기 (동률 처리)
    top5_df['rank'] = top5_df[target_score].rank(method='min', ascending=False).astype(int)

    # 텍스트 저장
    best_model_txt = os.path.join(analysis_root, output_txt_file_name)
    with open(best_model_txt, "w") as f:
        f.write("--- 🏆 전체 최고 성능 모델 요약 (Top 5 포함) ---\n\n")

        for rank in sorted(top5_df['rank'].unique()):
            rank_group = top5_df[top5_df['rank'] == rank]
            f.write(f"[{rank}등] ({rank_group.iloc[0][target_score]:.5f})\n")
            for _, row in rank_group.iterrows():
                model_name = row.get('model', '(모델명 없음)')
                f.write(f"  - {model_name}\n")
            f.write("\n")

        # 최고 모델 세부 정보
        best_row = sorted_df.iloc[0]
        f.write("\n--- 🥇 최고 모델 상세 ---\n")
        for k, v in best_row.items():
            f.write(f"{k:<15}: {v}\n")

    print(f"🏆 Top 5 및 최고 모델 요약 저장 완료: {best_model_txt}")

    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO 파인튜닝")
    parser.add_argument("--model_name", default="yolov8n")
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--training", default=False, action="store_true")
    parser.add_argument("--validate", default=False, action="store_true")
    parser.add_argument("--predict", default=False, action="store_true")
    parser.add_argument("--analysis", default=False, action="store_true")
    parser.add_argument("--final_analysis", default=None, type=str)

    args = parser.parse_args()

    os.makedirs(yolo_model_dir, exist_ok=True)
    os.makedirs(yolo_output_dir, exist_ok=True)

    # YOLO 가중치 다운로드 경로 설정
    settings.update({"weights_dir": yolo_model_dir})

    try:
        if args.training:
            train_model(args.model_name, args.epochs)
            plot_yolo_learning_curves(args.model_name)
            save_train_best_model_metrics(args.model_name)

        if args.validate:
            validate_model(args.model_name)
        
        if args.predict:
            predict_model(args.model_name)
        
        if args.analysis:
            plot_yolo_learning_curves(args.model_name)
            save_train_best_model_metrics(args.model_name)

        if args.final_analysis is not None:
            # 모든 모델을 처리한 후, 마지막 실행 시 전체 요약 실행
            summary_df = aggregate_all_model_metrics(args.final_analysis)
    except Exception as e:
        print(f"오류 발생: {e}")
        raise
