
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# p3_train_mlp.py와 같은 학습 설정 (모델만 바꿔서 비교하기 위해)
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionCNN(nn.Module):
    """
    1D-CNN: 시간축(30프레임)을 따라 합성곱을 한다.
    input : (N, 30, 99)  = (배치, 프레임, 33관절 x xyz)
    Conv1d는 (N, 채널, 길이)를 받으므로 (N, 99, 30)으로 바꿔서 넣는다.
    → 99개 좌표를 채널로 보고, 연속된 5프레임씩 보면서 움직임 패턴을 찾는다.
    """

    def __init__(self, num_features=99, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            # 5프레임(약 0.2초) 단위의 짧은 움직임 패턴
            nn.Conv1d(num_features, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # 앞 층의 패턴을 다시 묶어서 더 긴 구간(약 9프레임)의 패턴
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # 시간축 평균: 동작이 윈도우의 어느 시점에 나와도 같은 특징이 되게
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.transpose(1, 2)  # (N, 30, 99) -> (N, 99, 30)
        x = self.features(x)
        return self.classifier(x)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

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

    # Create 1D-CNN model
    num_classes = len(np.unique(y_train))
    model = ActionCNN(num_classes=num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ActionCNN | Parameters: {n_params:,}")

    # 클래스 가중치: Exp1과 동일 (모델만 바꾼 비교가 되도록 유지)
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

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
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

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_cnn.pth"
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
