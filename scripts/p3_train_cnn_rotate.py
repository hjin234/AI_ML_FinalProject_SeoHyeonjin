"""
Exp3: 1D-CNN + 회전 증강 (yaw rotation augmentation)

Exp2(p3_train_1D-CNN.py)와 모델, 학습 설정, 클래스 가중치를 똑같이 두고
"학습 데이터를 세로축(y) 기준으로 무작위 회전"하는 것만 추가했다.

가설: 테스트에서 straight가 틀린 이유는 카메라 각도(정면 / 45도)에 따라
      좌표가 달라지기 때문이다. 학습 때 여러 각도에서 본 것처럼 회전시키면
      각도 변화에 덜 민감해질 것이다.

- 회전은 학습(train)에만 적용한다. 검증과 테스트는 원본 그대로 둔다.
- 매 배치마다 샘플별로 새 각도를 뽑는다. 같은 윈도우도 epoch마다 다른 각도로 보게 된다.
- 좌표가 엉덩이 중심(원점)이라 원점 기준으로 회전하면 몸이 제자리에서 돈다.

실행:
  python scripts/p3_train_cnn_rotate.py | tee reports/evaluation/exp3_cnn_rotate_train_log.txt
"""
from pathlib import Path
import importlib.util

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Exp2와 같은 학습 설정
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# 회전 증강 범위: -45도 ~ +45도 (테스트 영상의 정면 / 45도 촬영을 덮는 범위)
MAX_YAW_DEG = 45.0

SAVE_PATH = MODEL_DIR / "exp3_cnn_rotate.pth"

# 파일 이름에 '-'가 있어서 일반 import가 안 되므로 경로로 불러온다
_spec = importlib.util.spec_from_file_location(
    "p3_train_1D_CNN", Path(__file__).resolve().parent / "p3_train_1D-CNN.py"
)
_cnn_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cnn_module)
ActionCNN = _cnn_module.ActionCNN  # Exp2와 완전히 같은 모델


def random_yaw_rotate(X, max_deg=MAX_YAW_DEG):
    """
    X: (B, 30, 99) → 샘플마다 y축(세로축) 기준 무작위 회전 → (B, 30, 99)

    y축 회전 = 사람 주위를 카메라가 옆으로 도는 것과 같다.
      x' =  cos(t) * x + sin(t) * z
      y' =  y                       (높이는 그대로)
      z' = -sin(t) * x + cos(t) * z
    """
    B, T, F = X.shape
    pts = X.reshape(B, T, 33, 3)

    theta = (torch.rand(B, device=X.device) * 2 - 1) * np.deg2rad(max_deg)
    c = torch.cos(theta).view(B, 1, 1)
    s = torch.sin(theta).view(B, 1, 1)

    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    x_new = c * x + s * z
    z_new = -s * x + c * z

    return torch.stack([x_new, y, z_new], dim=-1).reshape(B, T, F)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    print(f"Augmentation: random yaw rotation ±{MAX_YAW_DEG:.0f} deg (train only)")

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    num_classes = len(np.unique(y_train))
    model = ActionCNN(num_classes=num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ActionCNN | Parameters: {n_params:,}")

    # 클래스 가중치: Exp1, Exp2와 동일
    class_counts = np.bincount(y_train)
    class_weights = len(y_train) / (len(class_counts) * class_counts)
    print("Class counts: ", class_counts)
    print("Class weights:", np.round(class_weights, 3))

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32).to(device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training (회전 증강 적용)
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            X = random_yaw_rotate(X)   # ← Exp2와 다른 유일한 부분

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation (원본 그대로)
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    print(f"Saved: {SAVE_PATH}")


if __name__ == "__main__":
    main()
