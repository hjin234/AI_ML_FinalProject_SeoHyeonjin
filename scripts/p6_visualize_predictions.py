"""
테스트 영상 + 관절(정면/측면) + 실험별 예측 라벨을 한 화면에 그려서 MP4로 저장한다.

  왼쪽  : 원본 영상 (위에 정답 라벨)
  오른쪽: 3D 관절을 정면(x-y)과 측면(z-y)에서 본 모습
  아래  : 실험마다 현재 프레임의 예측 라벨과 확신도 (초록 = 정답, 빨강 = 오답)

예측은 p5_evaluate.py가 저장한 reports/evaluation/<실험>_per_window.csv 를 읽는다.
윈도우 i는 프레임 [i*STRIDE, i*STRIDE + SEQ_LENGTH) 를 덮으므로,
각 프레임에는 "중심이 가장 가까운 윈도우"의 예측을 표시한다.

사용 예:
  python scripts/p6_visualize_predictions.py --video straight_s2_front_01
  python scripts/p6_visualize_predictions.py --all --exps exp0_mlp_raw exp2_cnn
"""
from pathlib import Path
import sys
import argparse

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.viser_test import POSE_CONNECTIONS

VIDEO_DIR = ROOT / "data" / "test_videos"
KEYPOINT_DIR = ROOT / "data" / "test_keypoints"
EVAL_DIR = ROOT / "reports" / "evaluation"
OUTPUT_DIR = ROOT / "reports" / "visualization"

SEQ_LENGTH = 30  # p2와 같은 값
STRIDE = 15

DEFAULT_EXPS = ["exp0_mlp_raw", "exp1_class_weight", "exp2_cnn"]

# 화면 배치 (픽셀)
VIDEO_H = 960                 # 원본(1080x1920)을 540x960으로 줄인다
VIDEO_W = 540
PANEL_W = 480                 # 관절 패널 너비
PANEL_H = VIDEO_H // 2        # 정면 / 측면 패널 높이
PIXELS_PER_METER = 190
ROW_H = 44                    # 라벨 한 줄 높이

GREEN = (80, 200, 80)
RED = (60, 60, 230)
WHITE = (255, 255, 255)
GRAY = (150, 150, 150)
LEFT_COLOR = (255, 170, 60)   # 왼쪽 팔다리 (BGR: 파랑 계열)
RIGHT_COLOR = (60, 140, 255)  # 오른쪽 팔다리 (BGR: 주황 계열)
LEFT_JOINTS = {11, 13, 15, 23, 25, 27, 29, 31}


def load_keypoints(npz_path):
    """프레임 번호 -> (33, 3) 좌표"""
    data = np.load(npz_path, allow_pickle=True)["data"]
    data = data[np.lexsort((data[:, 1], data[:, 0]))]
    frames = {}
    for frame in np.unique(data[:, 0]).astype(int):
        rows = data[data[:, 0] == frame]
        if len(rows) == 33:
            frames[frame] = rows[:, 2:5].astype(float)
    return frames


def load_window_predictions(exp, video):
    """실험의 윈도우별 예측 중 이 영상 것만"""
    path = EVAL_DIR / f"{exp}_per_window.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없습니다. 먼저 p5_evaluate.py --name {exp} 를 실행하세요.")
    df = pd.read_csv(path)
    return df[df["video"] == video].sort_values("window_index").reset_index(drop=True)


def window_for_frame(frame_idx, n_windows):
    """frame_idx(검출 프레임 순서)를 덮는 윈도우 중 중심이 가장 가까운 것. 없으면 None"""
    best, best_dist = None, None
    for w in range(n_windows):
        start = w * STRIDE
        if start <= frame_idx < start + SEQ_LENGTH:
            dist = abs(frame_idx - (start + SEQ_LENGTH / 2))
            if best is None or dist < best_dist:
                best, best_dist = w, dist
    return best


def draw_skeleton(points, view, title):
    """
    points: (33, 3) 골반 중심 world 좌표 (y가 위)
    view  : "front" -> 화면 가로 = x, "side" -> 화면 가로 = z
    """
    panel = np.full((PANEL_H, PANEL_W, 3), 30, dtype=np.uint8)
    cx, cy = PANEL_W // 2, int(PANEL_H * 0.42)  # 골반(원점) 위치

    # 바닥 기준선 대신 원점 표시
    cv2.line(panel, (cx - 8, cy), (cx + 8, cy), GRAY, 1)
    cv2.line(panel, (cx, cy - 8), (cx, cy + 8), GRAY, 1)

    horizontal = points[:, 0] if view == "front" else points[:, 2]
    uv = np.stack([
        cx + horizontal * PIXELS_PER_METER,
        cy - points[:, 1] * PIXELS_PER_METER,
    ], axis=1).astype(int)

    for a, b in POSE_CONNECTIONS:
        color = LEFT_COLOR if a in LEFT_JOINTS and b in LEFT_JOINTS else (
            RIGHT_COLOR if a not in LEFT_JOINTS and b not in LEFT_JOINTS else WHITE)
        cv2.line(panel, tuple(uv[a]), tuple(uv[b]), color, 3, cv2.LINE_AA)
    for j in range(11, 33):
        cv2.circle(panel, tuple(uv[j]), 4, WHITE, -1, cv2.LINE_AA)
    cv2.circle(panel, tuple(uv[0]), 7, WHITE, 2, cv2.LINE_AA)  # 코(머리)

    cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
    return panel


def draw_label_panel(width, rows, frame_text):
    """rows: [(실험 이름, 예측 라벨, 확신도, 정답 여부 or None)]"""
    height = ROW_H * (len(rows) + 1) + 10
    panel = np.full((height, width, 3), 20, dtype=np.uint8)
    cv2.putText(panel, frame_text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GRAY, 2, cv2.LINE_AA)

    for i, (exp, pred, conf, correct) in enumerate(rows):
        y = ROW_H * (i + 2) - 8
        cv2.putText(panel, exp, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2, cv2.LINE_AA)
        if pred is None:
            text, color = "-", GRAY
        else:
            text = f"{pred}  {conf:.2f}"
            color = GREEN if correct else RED
        cv2.putText(panel, text, (width // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return panel


def render_video(video, exps):
    class_name = video.split("_")[0]
    video_path = VIDEO_DIR / f"{video}.mp4"
    npz_path = KEYPOINT_DIR / class_name / f"{video}.npz"

    keypoints = load_keypoints(npz_path)
    frame_order = {f: i for i, f in enumerate(sorted(keypoints))}  # 원본 프레임 -> 검출 순서
    predictions = {exp: load_window_predictions(exp, video) for exp in exps}

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{video}.mp4"
    writer = None

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 왼쪽: 원본 영상 + 정답
        left = cv2.resize(frame, (VIDEO_W, VIDEO_H))
        cv2.rectangle(left, (0, 0), (VIDEO_W, 50), (20, 20, 20), -1)
        cv2.putText(left, f"TRUE: {class_name}", (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2, cv2.LINE_AA)

        # 오른쪽: 관절 정면 / 측면
        if frame_idx in keypoints:
            pts = keypoints[frame_idx]
            right = np.vstack([
                draw_skeleton(pts, "front", "Front (x-y)"),
                draw_skeleton(pts, "side", "Side (z-y)"),
            ])
        else:
            right = np.full((VIDEO_H, PANEL_W, 3), 30, dtype=np.uint8)
            cv2.putText(right, "no pose", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GRAY, 2)

        # 아래: 실험별 예측
        rows = []
        order = frame_order.get(frame_idx)
        for exp, df in predictions.items():
            w = None if order is None else window_for_frame(order, len(df))
            if w is None:
                rows.append((exp, None, None, None))
            else:
                r = df.iloc[w]
                rows.append((exp, r["pred"], float(r["confidence"]), r["pred"] == r["true"]))

        top = np.hstack([left, right])
        bottom = draw_label_panel(top.shape[1], rows,
                                  f"{video}   frame {frame_idx + 1}/{n_frames}   (green = correct, red = wrong)")
        canvas = np.vstack([top, bottom])

        if writer is None:
            h, w = canvas.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(canvas)
        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    print(f"Saved: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Render test videos with skeleton and predicted labels.")
    parser.add_argument("--video", help="예: straight_s2_front_01")
    parser.add_argument("--all", action="store_true", help="테스트 영상 전부")
    parser.add_argument("--exps", nargs="+", default=DEFAULT_EXPS,
                        help="reports/evaluation/<이름>_per_window.csv 의 실험 이름들")
    args = parser.parse_args()

    if args.all:
        videos = sorted(p.stem for p in VIDEO_DIR.glob("*.mp4"))
    elif args.video:
        videos = [args.video]
    else:
        parser.error("--video 이름 또는 --all 을 지정하세요.")

    for video in videos:
        render_video(video, args.exps)


if __name__ == "__main__":
    main()
