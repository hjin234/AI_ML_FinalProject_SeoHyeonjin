from pathlib import Path
import sys
import json
import argparse
from importlib import import_module

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록 (p4와 같은 방식)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# 학습 때와 "똑같은" 전처리를 쓰기 위해 p2의 함수를 그대로 가져온다
p2 = import_module("p2_create_dataset")
load_raw_keypoints = p2.load_raw_keypoints
create_sequences = p2.create_sequences

# 학습에 사용한 모델 클래스: --model 옵션으로 고른다
MODELS = {
    "mlp": ("p3_train_mlp", "ActionMLP", ROOT / "checkpoints" / "best_mlp.pth"),
    "cnn": ("p3_train_1D-CNN", "ActionCNN", ROOT / "checkpoints" / "best_cnn.pth"),
}
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"
OUTPUT_DIR = ROOT / "reports" / "evaluation"


def load_test_windows(test_dir, labels):
    """
    test_dir/<class>/*.npz 를 읽어서 30프레임 윈도우로 자른다.
    return: X (N, 30, 99), y (N,), video_ids (N,), video_names (list)
    """
    X, y, video_ids, video_names = [], [], [], []

    for class_name, class_id in sorted(labels.items(), key=lambda kv: kv[1]):
        class_dir = test_dir / class_name
        if not class_dir.is_dir():
            print(f"  ⚠️ No test folder for class: {class_name}")
            continue

        for path in sorted(class_dir.glob("*.npz")):
            motion = load_raw_keypoints(path)
            sequences = create_sequences(motion)

            if not sequences:
                print(f"  Skipped (too short): {path.name}")
                continue

            video_id = len(video_names)
            video_names.append(path.stem)

            X.extend(sequences)
            y.extend([class_id] * len(sequences))
            video_ids.extend([video_id] * len(sequences))

    if not X:
        raise RuntimeError(f"No test keypoints found: {test_dir}")

    return (np.asarray(X, dtype=np.float32), np.asarray(y),
            np.asarray(video_ids), video_names)


def confusion_matrix(y_true, y_pred, num_classes):
    """행 = 정답, 열 = 예측"""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm, class_names, title, save_path):
    # 행(정답) 기준 비율: 각 클래스의 윈도우 중 몇 %를 무엇으로 예측했나
    row_sum = cm.sum(axis=1, keepdims=True)
    ratio = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = "white" if ratio[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({ratio[i, j]:.0%})",
                    ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test videos.")
    parser.add_argument("--model", choices=MODELS.keys(), default="mlp",
                        help="mlp 또는 cnn")
    parser.add_argument("--model-path", type=Path, default=None,
                        help="체크포인트 경로 (생략하면 best_mlp.pth / best_cnn.pth)")
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--name", default="exp0_mlp_raw",
                        help="실험 이름 (결과 파일 이름에 붙는다)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load class labels
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {v: k for k, v in labels.items()}
    class_names = [id_to_label[i] for i in range(len(labels))]

    # Load trained model
    module_name, class_name, default_path = MODELS[args.model]
    model_class = getattr(import_module(module_name), class_name)
    model_path = args.model_path or default_path
    print(f"Model: {class_name} | Checkpoint: {model_path}")

    model = model_class(num_classes=len(labels)).to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()

    # Load test data
    X, y, video_ids, video_names = load_test_windows(args.test_dir, labels)
    print(f"Test videos: {len(video_names)} | Test windows: {len(X)}")

    # Predict every window
    with torch.no_grad():
        logits = model(torch.from_numpy(X).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()

    window_pred = probabilities.argmax(axis=1)

    # 1) Window-level accuracy
    window_acc = (window_pred == y).mean()

    # 2) Video-level accuracy: 영상 하나의 윈도우 확률을 평균 내서 하나로 예측 (p4와 같은 방식)
    rows = []
    for vid, name in enumerate(video_names):
        mask = video_ids == vid
        true_id = int(y[mask][0])
        avg_prob = probabilities[mask].mean(axis=0)
        pred_id = int(avg_prob.argmax())

        rows.append({
            "video": name,
            "true": id_to_label[true_id],
            "pred": id_to_label[pred_id],
            "confidence": round(float(avg_prob[pred_id]), 3),
            "windows": int(mask.sum()),
            "window_acc": round(float((window_pred[mask] == true_id).mean()), 3),
            "correct": pred_id == true_id,
        })

    video_df = pd.DataFrame(rows)
    video_acc = video_df["correct"].mean()

    # 3) Per-class recall (윈도우 기준)
    cm = confusion_matrix(y, window_pred, len(labels))
    print("\nPer-class recall (window):")
    for i, name in enumerate(class_names):
        total = cm[i].sum()
        recall = cm[i, i] / total if total else 0.0
        print(f"  {name:9s}: {recall:.3f}  ({cm[i, i]}/{total})")

    print("\nPer-video results:")
    print(video_df.to_string(index=False))

    print(f"\nWindow accuracy: {window_acc:.3f}  ({(window_pred == y).sum()}/{len(y)})")
    print(f"Video accuracy:  {video_acc:.3f}  ({video_df['correct'].sum()}/{len(video_df)})")

    # Save results
    video_df.to_csv(OUTPUT_DIR / f"{args.name}_per_video.csv", index=False)
    pd.DataFrame({
        "video": [video_names[v] for v in video_ids],
        "window_index": np.concatenate([np.arange((video_ids == v).sum()) for v in range(len(video_names))]),
        "true": [id_to_label[int(t)] for t in y],
        "pred": [id_to_label[int(p)] for p in window_pred],
        "confidence": probabilities.max(axis=1).round(3),
    }).to_csv(OUTPUT_DIR / f"{args.name}_per_window.csv", index=False)

    plot_confusion_matrix(
        cm, class_names,
        f"{args.name} (window acc {window_acc:.3f})",
        OUTPUT_DIR / f"{args.name}_confusion_matrix.png",
    )


if __name__ == "__main__":
    main()
