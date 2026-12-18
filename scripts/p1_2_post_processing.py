import argparse
import os
import sys
from glob import glob

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.temporal_outliers import remove_temporal_outliers

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

# 미터 단위. min_jump를 높이면 큰 튐만 제거하므로 더 보수적으로 동작.
OUTLIER_OPTIONS = dict(
    window_radius=5,
    threshold_scale=6.0,
    min_jump=0.12,
    max_outlier_frames=2,
    return_ratio=0.5,
)

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path, return_frame_numbers=False): #원본 데이터 읽기
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"] #np.load(): .npz 파일 열기, ["data"] 그 안에서 "data"라는 이름으로 저장된 배열 꺼냄
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = [] #프레임별 좌표 배열을 담을 빈 리스트

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    seq = np.array(pts_seq)   # (T,33,3)
    if return_frame_numbers:
        return seq, np.sort(df["frame"].unique()).astype(int)
    return seq


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path, visibility=None):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    if visibility is None:
        visibility = np.ones((T, n_landmarks))
    visibility = np.asarray(visibility)
    if visibility.shape != (T, n_landmarks) or not np.isfinite(visibility).all():
        raise ValueError("visibility must be finite and match (T, landmarks)")

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                float(visibility[t, landmark])
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

#hand csv 따로
def export_hand_csv(npz_path, raw_seq, output_path, cleaned_seq=None):
    columns = [
        "frame", "hand_id", "landmark",
        "x", "y", "z", "handedness_score",
    ]

    with np.load(npz_path, allow_pickle=False) as saved:
        if "hand_data" not in saved.files:
            print(f"손 데이터 없음 → {npz_path}")
            return

        hand_data = saved["hand_data"].copy()

        #몸이 검출된 원본 프레임 번호, 오름차순
        source_frames = np.unique(saved["data"][:, 0]).astype(int)

    hands = pd.DataFrame(hand_data, columns=columns)

    frame_map = {
        source_frame: output_frame
        for output_frame, source_frame in enumerate(source_frames)
    }

    hands["frame"] = hands["frame"].map(frame_map)

    #대응하는 몸 프레임이 없는 손 데이터 제외
    hands = hands.dropna(subset=["frame"]).copy()
    hands = hands.astype({
        "frame": int,
        "hand_id": int,
        "landmark": int,
    })

    frame_indices = hands["frame"].to_numpy(dtype=int)

    if cleaned_seq is None:
        cleaned_seq = raw_seq

    # 몸의 손목이 보정되면 손 전체도 동일한 양만큼 이동해 연결 유지.
    wrist_ids = np.where(hands["hand_id"].to_numpy() == 0, 15, 16)
    wrist_delta = (
        cleaned_seq[frame_indices, wrist_ids]
        - raw_seq[frame_indices, wrist_ids]
    )
    hands[["x", "y", "z"]] = hands[["x", "y", "z"]].to_numpy() + wrist_delta

    #보정된 몸과 같은 프레임별 바닥 높이
    ground_y = np.minimum(
        cleaned_seq[:, 31, 1],
        cleaned_seq[:, 32, 1],
    )

    #몸의 높이 보정과 동일하게 이동하고 음수는 0으로 제한
    hands["y"] = np.maximum(
        hands["y"].to_numpy() - ground_y[frame_indices],
        0.0,
    )

    hands = hands.sort_values(["frame", "hand_id", "landmark"])

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    hands.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Saved hand CSV → {output_path}")
    print(f"Hand data rows: {len(hands)}")

def main(preview=True):
    # 가장 최근에 추출한 파일을 마지막에 처리하고 미리보기로 재생
    paths = sorted(
        glob(f"{RAW_KEYPOINTS_DIR}/*.npz"),
        key=os.path.getmtime,
    )
    print(f"Found {len(paths)} raw keypoint files")

    if not paths:
        print("No raw keypoint files to process.")
        return

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq, frame_numbers = load_raw_keypoints(path, return_frame_numbers=True)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # 2) 이상치 제거 → 원본은 유지하고 보정 좌표와 마스크를 별도 저장.
        cleaned_seq, outlier_mask = remove_temporal_outliers(
            raw_seq, frame_numbers, **OUTLIER_OPTIONS
        )
        np.save(os.path.join(OUT_DIR, f"{base}_cleaned.npy"), cleaned_seq)
        np.savez(
            os.path.join(OUT_DIR, f"{base}_outliers.npz"),
            frame_numbers=frame_numbers,
            mask=outlier_mask,
        )
        print(
            f"Outliers corrected: {outlier_mask.sum()} landmarks "
            f"across {np.any(outlier_mask, axis=1).sum()} frames"
        )

        # 3) 바닥 높이는 이상치를 제거한 좌표로 계산.
        target_seq = create_height_corrected_target(cleaned_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)
        
        hand_output_path = os.path.join(
            OUT_DIR,
            f"{base}_hands_target.csv",
        )

        export_hand_csv(path, raw_seq, hand_output_path, cleaned_seq=cleaned_seq)
        
    print("\nDone processing all keypoint files.")

    if not preview:
        return

    # IF you want to visualize the output
    from utils.viser_test import PoseViser

    print(f"Viser preview → {target_out_path}")
    raw = np.load(target_out_path)
    print(raw.shape)
    vis = PoseViser(fps=60)
    vis.play_sequence(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remove pose spikes and export Unity CSV files.")
    parser.add_argument("--no-preview", action="store_true", help="Skip the Viser preview server")
    args = parser.parse_args()
    main(preview=not args.no_preview)
