import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p1_3_visibility_processing import process_file as process_visibility, HAND_COLUMNS
from scripts.p1_4_smoothing import process_video as process_smoothing
from scripts.p1_5_ground_contact import process_video as process_ground

BODY_COLUMNS = ["frame", "landmark", "x", "y", "z", "visibility"]


def validate_unity_clip(body_path, hand_path, quality_path):
    """Validate the exact exported rows against final coordinates and wrists."""
    body, hands = pd.read_csv(body_path), pd.read_csv(hand_path)
    with np.load(quality_path, allow_pickle=False) as saved:
        target, source_frames = saved["target"], saved["frame_numbers"]
        if target.shape != (len(source_frames), 33, 3) or not np.isfinite(target).all():
            raise ValueError("final target must be finite (T, 33, 3)")
        if np.any(np.diff(source_frames) != 1):
            raise ValueError("a Unity clip must not join separate source intervals")
        if list(body.columns) != BODY_COLUMNS or len(body) != len(target) * 33:
            raise ValueError("invalid body CSV header or row count")
        if not np.isfinite(body.to_numpy(dtype=float)).all():
            raise ValueError("body CSV contains invalid values")
        np.testing.assert_array_equal(body.frame, np.repeat(np.arange(len(target)), 33))
        np.testing.assert_array_equal(body.landmark, np.tile(np.arange(33), len(target)))
        np.testing.assert_allclose(body[["x", "y", "z"]], target.reshape(-1, 3), atol=1e-12)
        np.testing.assert_allclose(body.visibility.to_numpy(dtype=float).reshape(-1, 33), np.nan_to_num(saved["visibility"]))
        if list(hands.columns) != HAND_COLUMNS or not np.isfinite(hands.to_numpy(dtype=float)).all():
            raise ValueError("invalid hand CSV header/values")
        if len(hands):
            if (hands.duplicated(["frame", "hand_id", "landmark"]).any()
                    or not np.isin(hands.hand_id, [0, 1]).all()
                    or not np.isin(hands.frame, np.arange(len(target))).all()
                    or not np.isin(hands.landmark, np.arange(21)).all()
                    or not (hands.groupby(["frame", "hand_id"]).size() == 21).all()):
                raise ValueError("hands must contain complete, unique 21-point poses on body frames")
            for side, wrist_id in ((0, 15), (1, 16)):
                wrists = hands[(hands.hand_id == side) & (hands.landmark == 0)]
                np.testing.assert_allclose(wrists[["x", "y", "z"]], target[wrists.frame.to_numpy(dtype=int), wrist_id], atol=1e-12)
        return {"frames": len(target), "body_rows": len(body), "hand_rows": len(hands),
                "source_start_frame": int(source_frames[0]), "source_end_frame": int(source_frames[-1]),
                "height_uncertain_frames": int((~saved["height_valid"]).sum()),
                "boxing_quality_frames": int(saved["training_valid"].sum()),
                "ground_training_valid_frames": int(saved["ground_training_valid"].sum())}


def source_video_info(path):
    """Optional read-only video metadata; exported coordinates are not resampled."""
    probe = shutil.which("ffprobe")
    if not path.is_file() or probe is None:
        return None
    try:
        result = subprocess.run(
            [probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=avg_frame_rate,r_frame_rate,nb_frames", "-of", "json", str(path)],
            capture_output=True, text=True, check=True, timeout=20,
        )
        streams = json.loads(result.stdout).get("streams", [])
        return {"path": str(path.resolve()), **streams[0]} if streams else None
    except (subprocess.SubprocessError, json.JSONDecodeError):
        return None


def copy_output(source, destination):
    temporary = destination.with_name(f".{destination.name}.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def run_pipeline(input_dir, work_dir, output_dir, *, window_length=5, polyorder=2,
                 video_dir=None):
    input_dir, work_dir, output_dir = map(Path, (input_dir, work_dir, output_dir))
    paths = sorted(input_dir.glob("*.npz"))
    if not paths:
        raise ValueError(f"No raw keypoints found: {input_dir}")
    if output_dir.resolve() == input_dir.resolve():
        raise ValueError("output directory must differ from raw input")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    previous_files = []
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_files = [f for c in previous.get("clips", []) for f in c["files"].values()]
    clips = []
    for path in paths:
        print(f"Processing complete pipeline: {path.stem}")
        visibility = process_visibility(path, work_dir / "visibility")
        visibility_path = work_dir / "visibility" / path.stem / "manifest.json"
        smoothing = process_smoothing(visibility_path, work_dir / "smoothing",
                                      window_length=window_length, polyorder=polyorder)
        smoothing_path = work_dir / "smoothing" / path.stem / "manifest.json"
        ground = process_ground(smoothing_path, work_dir / "ground_contact")
        ground_dir = work_dir / "ground_contact" / path.stem
        video = source_video_info(Path(video_dir) / f"{path.stem}.mp4") if video_dir else None
        for segment in ground["segments"]:
            # Keep multiple clips separate when a genuine core/detection gap exists.
            prefix = path.stem if len(ground["segments"]) == 1 else f'{path.stem}_seg{segment["segment_id"]:03d}'
            names = {"body_csv": f"{prefix}_final_target.csv",
                     "hands_csv": f"{prefix}_final_hands_target.csv",
                     "quality_npz": f"{prefix}_final_quality.npz"}
            body, hands, quality = [ground_dir / f for f in segment["files"]]
            metrics = validate_unity_clip(body, hands, quality)
            hashes = {key: copy_output(src, output_dir / names[key])
                      for key, src in zip(names, (body, hands, quality))}
            clips.append({"video": path.stem, "segment_id": segment["segment_id"],
                          "source_npz": str(path.resolve()), "fps": visibility.get("fps"),
                          "source_video": video, "files": names, "sha256": hashes, **metrics})
        if ground["retained_frames"] != smoothing["retained_frames"]:
            raise ValueError("ground stage unexpectedly changed the number of retained frames")
    result = {
        "pipeline": ["role-specific visibility and caution checks", "short gap interpolation",
                     "outlier correction within usable joint runs", "Savitzky-Golay smoothing",
                     "foot-contact inference and common body-height correction", "Unity paired CSV export"],
        "smoothing": {"window_length": window_length, "polyorder": polyorder},
        "input_dir": str(input_dir.resolve()), "work_dir": str(work_dir.resolve()),
        "timing": "source frame order retained; no resampling; see fps/source_video metadata",
        "unity_loader_notes": [
            "Select this folder; select a *_final_target.csv body file; hands load automatically.",
            "Current Unity ImportCSVData additionally applies its own moving average to body landmarks.",
            "Current RealTimeAnimation supports 30/60 FPS; source video metadata can differ (including variable FPS).",
        ],
        "total_frames": sum(c["frames"] for c in clips),
        "height_uncertain_frames": sum(c["height_uncertain_frames"] for c in clips),
        "clips": clips,
    }
    temporary = manifest_path.with_name(".manifest.json.tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    current_files = {f for c in clips for f in c["files"].values()}
    for filename in previous_files:
        if filename not in current_files and Path(filename).name == filename:
            previous = output_dir / filename
            if previous.is_file() and "_final_" in filename:
                previous.unlink()
    (output_dir / "UNITY_IMPORT.txt").write_text(
        "Unity 가져오기\n"
        "1. CSV Loader: Load CSV File Directory → 이 final_unity 폴더 선택\n"
        "2. *_final_target.csv 중 몸 CSV 선택 → Import CSV\n"
        "3. 같은 폴더의 *_final_hands_target.csv는 자동으로 불러옵니다.\n"
        "4. 각 CSV의 frame은 0부터 시작합니다. quality.npz의 frame_numbers는 원본 번호입니다.\n\n"
        "적용 순서: visibility/누락·주의 검사 → 이상치 제거 → smoothing → 접지 기반 높이 보정\n"
        "미해결 원본 좌표·높이 불확실 상태는 quality.npz에 표시돼 있습니다.\n"
        "현재 Unity 로더는 CSV를 읽은 뒤 몸 관절에 추가 이동평균을 적용합니다.\n"
        "현재 Unity 재생 속도 선택은 30/60 FPS입니다. 원본 속도는 manifest.json의 fps/source_video를 확인하세요.\n"
        "이 내보내기는 원본 순서를 유지합니다. FPS가 다르거나 VFR 영상이면 정확한 시간 재생에는 타임스탬프 대응이 필요합니다.\n",
        encoding="utf-8",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "raw_keypoints")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "final_unity")
    parser.add_argument("--video-dir", type=Path, default=ROOT / "boxing_my_video")
    parser.add_argument("--window-length", type=int, default=5)
    parser.add_argument("--polyorder", type=int, default=2)
    args = parser.parse_args()
    try:
        result = run_pipeline(args.input_dir, args.work_dir, args.output_dir,
                              window_length=args.window_length, polyorder=args.polyorder,
                              video_dir=args.video_dir)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"total_frames": result["total_frames"], "height_uncertain_frames": result["height_uncertain_frames"],
                      "clips": [{"video": c["video"], "frames": c["frames"], "files": c["files"]} for c in result["clips"]]},
                     ensure_ascii=False, indent=2))
    print(f"Unity CSV folder: {args.output_dir}")


if __name__ == "__main__":
    main()
