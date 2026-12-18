"""
실시간 확인용 뷰어 (viser, 브라우저에서 열림)

  - 왼쪽 3D 화면 : 관절 스켈레톤 (마우스로 돌려보기 가능)
  - 오른쪽 패널  : 원본 영상 프레임, 정답, 실험(모델)별 예측 + 4개 클래스 확률 막대
  - 재생/정지, 속도, 프레임 슬라이더, 영상 선택

예측은 CSV가 아니라 체크포인트(.pth)를 직접 불러서 계산한다.
→ 새 실험을 하면 EXPERIMENTS에 한 줄만 추가하면 된다.

실행:
  python scripts/p7_live_viewer.py
  → 브라우저에서 http://localhost:8080
"""
from pathlib import Path
import sys
import json
import time
import threading
from importlib import import_module

import cv2
import numpy as np
import torch
import viser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import POSE_CONNECTIONS

p2 = import_module("p2_create_dataset")  # 학습 때와 같은 전처리 (30프레임, stride 15)

VIDEO_DIR = ROOT / "data" / "test_videos"
KEYPOINT_DIR = ROOT / "data" / "test_keypoints"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
CKPT_DIR = ROOT / "checkpoints"

# 실험 이름: (모델 파일, 모델 클래스, 체크포인트)
EXPERIMENTS = {
    "exp0_mlp_raw":      ("p3_train_mlp",    "ActionMLP", CKPT_DIR / "exp0_mlp_raw.pth"),
    "exp1_class_weight": ("p3_train_mlp",    "ActionMLP", CKPT_DIR / "exp1_class_weight.pth"),
    "exp2_cnn":          ("p3_train_1D-CNN", "ActionCNN", CKPT_DIR / "exp2_cnn.pth"),
    "exp3_cnn_rotate":   ("p3_train_1D-CNN", "ActionCNN", CKPT_DIR / "exp3_cnn_rotate.pth"),
}

IMAGE_HEIGHT = 640           # 3D 화면에 띄울 원본 영상 해상도 (세로 픽셀)
LEFT_JOINTS = {11, 13, 15, 23, 25, 27, 29, 31}
LEFT_COLOR = np.array([0.25, 0.65, 1.0])   # 파랑 = 왼쪽
RIGHT_COLOR = np.array([1.0, 0.55, 0.2])   # 주황 = 오른쪽
CENTER_COLOR = np.array([0.9, 0.9, 0.9])


# ---------------------------------------------------------------- data
def load_models(num_classes):
    models = {}
    for name, (module, cls, ckpt) in EXPERIMENTS.items():
        if not ckpt.exists():
            print(f"  ⚠️ skip {name}: {ckpt.name} 없음")
            continue
        model = getattr(import_module(module), cls)(num_classes=num_classes)
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()
        models[name] = model
        print(f"  loaded {name} ({cls})")
    return models


def load_video(name, models):
    """영상 프레임, 관절, 실험별 윈도우 확률을 한 번에 준비"""
    class_name = name.split("_")[0]
    motion = p2.load_raw_keypoints(KEYPOINT_DIR / class_name / f"{name}.npz").astype(np.float32)

    # 발이 바닥(y=0) 근처에 오도록 영상 전체에 같은 값만큼 올린다 (프레임별 보정 X)
    motion[:, :, 1] -= np.median(np.minimum(motion[:, 31, 1], motion[:, 32, 1]))

    cap = cv2.VideoCapture(str(VIDEO_DIR / f"{name}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (int(w * IMAGE_HEIGHT / h), IMAGE_HEIGHT))
        # viser 이미지 판은 세로축이 아래(-y) 방향이라, y가 위인 이 장면에서는 뒤집어서 넣는다
        frames.append(np.ascontiguousarray(np.flipud(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
    cap.release()

    # 학습과 같은 방식으로 자르고(p2), 모델마다 윈도우별 확률 계산
    sequences = np.asarray(p2.create_sequences(p2.load_raw_keypoints(
        KEYPOINT_DIR / class_name / f"{name}.npz")), dtype=np.float32)
    probs = {}
    with torch.no_grad():
        for exp, model in models.items():
            probs[exp] = torch.softmax(model(torch.from_numpy(sequences)), dim=1).numpy()

    n = min(len(frames), len(motion))
    return {"name": name, "true": class_name, "fps": fps,
            "frames": frames[:n], "motion": motion[:n], "probs": probs}


def window_for_frame(i, n_windows):
    """프레임 i를 덮는 윈도우 중 중심이 가장 가까운 것 (없으면 None)"""
    candidates = [w for w in range(n_windows)
                  if w * p2.STRIDE <= i < w * p2.STRIDE + p2.SEQ_LENGTH]
    if not candidates:
        return None
    return min(candidates, key=lambda w: abs(i - (w * p2.STRIDE + p2.SEQ_LENGTH / 2)))


# ---------------------------------------------------------------- html
def prediction_html(video, i, class_names):
    rows = [f"<div style='font-size:15px;margin-bottom:6px'><b>TRUE: {video['true']}</b>"
            f" &nbsp; frame {i + 1}/{len(video['frames'])}</div>"]

    for exp, p in video["probs"].items():
        w = window_for_frame(i, len(p))
        if w is None:
            rows.append(f"<div style='margin:6px 0;color:#888'>{exp}: - (윈도우 밖)</div>")
            continue

        prob = p[w]
        pred = class_names[int(prob.argmax())]
        color = "#2e9e44" if pred == video["true"] else "#d33"
        bars = "".join(
            f"<div style='display:flex;align-items:center;font-size:11px'>"
            f"<span style='width:62px'>{c}</span>"
            f"<div style='flex:1;background:#eee;height:9px;margin:0 6px'>"
            f"<div style='width:{prob[k] * 100:.0f}%;height:9px;"
            f"background:{'#2e9e44' if c == video['true'] else '#999'}'></div></div>"
            f"<span style='width:34px;text-align:right'>{prob[k]:.2f}</span></div>"
            for k, c in enumerate(class_names))
        rows.append(
            f"<div style='margin:8px 0;padding:6px;border-left:4px solid {color}'>"
            f"<div style='font-size:13px'>{exp} &nbsp; <span style='color:{color};font-weight:bold'>"
            f"{pred}</span> <span style='color:#888'>(window {w})</span></div>{bars}</div>")
    return "".join(rows)


# ---------------------------------------------------------------- main
def main():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    print("Loading models...")
    models = load_models(len(class_names))
    video_names = sorted(p.stem for p in VIDEO_DIR.glob("*.mp4"))

    server = viser.ViserServer()
    server.scene.set_up_direction("+y")

    # 바닥 격자 (y = 0 평면)
    grid = np.arange(-1.5, 1.51, 0.25)
    lines = [[[x, 0, -1.5], [x, 0, 1.5]] for x in grid] + [[[-1.5, 0, z], [1.5, 0, z]] for z in grid]
    server.scene.add_line_segments("/grid", points=np.array(lines),
                                   colors=np.full((len(lines), 2, 3), 0.6), line_width=1.0)

    seg_colors = np.array([
        [LEFT_COLOR] * 2 if a in LEFT_JOINTS and b in LEFT_JOINTS
        else [RIGHT_COLOR] * 2 if a not in LEFT_JOINTS and b not in LEFT_JOINTS
        else [CENTER_COLOR] * 2
        for a, b in POSE_CONNECTIONS])
    skeleton = server.scene.add_line_segments(
        "/skeleton", points=np.zeros((len(POSE_CONNECTIONS), 2, 3)), colors=seg_colors, line_width=4.0)
    joints = server.scene.add_point_cloud(
        "/joints", points=np.zeros((33, 3)), colors=np.full((33, 3), 1.0), point_size=0.03)

    # GUI
    gui_video = server.gui.add_dropdown("Video", tuple(video_names), initial_value=video_names[0])
    gui_play = server.gui.add_checkbox("Playing", True)
    gui_speed = server.gui.add_dropdown("Speed", ("0.25", "0.5", "1.0"), initial_value="1.0")
    gui_frame = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    gui_pred = server.gui.add_html("")

    # 원본 영상: 3D 화면에서 스켈레톤 왼쪽에 세워서 띄운다 (높이 1.8m 판)
    video_h_m = 1.8
    video_w_m = video_h_m * 9 / 16
    video_plane = server.scene.add_image(
        "/video", image=np.zeros((IMAGE_HEIGHT, int(IMAGE_HEIGHT * 9 / 16), 3), dtype=np.uint8),
        render_width=video_w_m, render_height=video_h_m,
        position=(-(video_w_m / 2 + 0.7), video_h_m / 2, 0.0), jpeg_quality=80)

    # 브라우저가 연결되면 카메라를 정면에 둬서 영상과 스켈레톤이 나란히 보이게 한다
    @server.on_client_connect
    def _(client):
        # 오른쪽 GUI 패널에 가리지 않도록 시선을 오른쪽으로 조금 옮긴다
        client.camera.position = (0.15, 1.0, 3.0)
        client.camera.look_at = (0.15, 0.9, 0.0)

    state = {"video": None}
    lock = threading.Lock()

    def show_frame(i):
        video = state["video"]
        if video is None:
            return
        i = int(np.clip(i, 0, len(video["frames"]) - 1))
        pts = video["motion"][i]
        skeleton.points = np.array([[pts[a], pts[b]] for a, b in POSE_CONNECTIONS])
        joints.points = pts
        video_plane.image = video["frames"][i]
        gui_pred.content = prediction_html(video, i, class_names)

    def switch_video(name):
        with lock:
            print(f"Loading {name} ...")
            state["video"] = load_video(name, models)
            gui_frame.max = len(state["video"]["frames"]) - 1
            gui_frame.value = 0
            show_frame(0)

    @gui_video.on_update
    def _(_):
        switch_video(gui_video.value)

    @gui_frame.on_update
    def _(_):
        show_frame(gui_frame.value)

    switch_video(video_names[0])
    print("\nOpen browser → http://localhost:8080  (Ctrl+C to quit)")

    # 재생 루프
    while True:
        video = state["video"]
        if video is not None and gui_play.value:
            nxt = gui_frame.value + 1
            gui_frame.value = 0 if nxt > gui_frame.max else nxt  # 끝나면 처음부터 반복
        fps = video["fps"] if video else 30
        time.sleep(1.0 / (fps * float(gui_speed.value)))


if __name__ == "__main__":
    main()
