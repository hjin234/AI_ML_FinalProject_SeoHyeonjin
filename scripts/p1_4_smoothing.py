import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p1_2_post_processing import create_height_corrected_target, export_unity_csv
from scripts.p1_3_visibility_processing import export_segment_hands
from utils.temporal_smoothing import smooth_pose_sequence, smooth_usable_runs


def second_difference_rms_cm(coordinates):
    """Discrete second-difference RMS in cm/frame², not physical acceleration."""
    if len(coordinates) < 3:
        return None
    second = np.diff(coordinates, n=2, axis=0) * 100
    return float(np.sqrt(np.mean(np.sum(second ** 2, axis=2))))


def process_video(manifest_path, output_root, *, window_length=7, polyorder=2):
    manifest_path = Path(manifest_path)
    upstream = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = upstream["video"]
    destination = Path(output_root) / name
    if destination.resolve() == manifest_path.parent.resolve():
        raise ValueError("smoothing output must be separate from the visibility input")
    # Validate options even when there are no usable clips.
    smooth_pose_sequence(np.empty((0, 33, 3)), window_length=window_length, polyorder=polyorder)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_out = destination / "manifest.json"
    previous_files = []
    if manifest_out.exists():
        old = json.loads(manifest_out.read_text(encoding="utf-8"))
        previous_files = [f for s in old.get("segments", []) for f in s["files"]]

    source = Path(upstream["source"])
    if not source.is_absolute():
        raise ValueError("upstream manifest source must be an absolute path")
    with np.load(source, allow_pickle=False) as saved:
        hand_data = saved["hand_data"].copy() if "hand_data" in saved else np.empty((0, 7))

    clips = []
    changes = []
    for clip in upstream["segments"]:
        data_files = [f for f in clip["files"] if f.endswith("_data.npz")]
        if len(data_files) != 1 or Path(data_files[0]).name != data_files[0]:
            raise ValueError("each clip must have one local _data.npz file")
        with np.load(manifest_path.parent / data_files[0], allow_pickle=False) as saved:
            before = saved["coordinates"].copy()
            frames = saved["frame_numbers"].copy()
            visibility = saved["visibility"].copy()
            interpolated = saved["interpolated"].copy()
            outliers = saved["outliers"].copy()
            quality_masks = {key: saved[key].copy() for key in (
                "usable", "unresolved", "fallback", "training_valid", "legs_valid",
                "full_body_valid", "caution_rejected",
            ) if key in saved}
        usable = quality_masks.get("usable", np.ones(before.shape[:2], dtype=bool))
        smoothed, smoothing_windows = smooth_usable_runs(
            before, usable, frames, window_length=window_length, polyorder=polyorder)
        effective = int(smoothing_windows.max()) if smoothing_windows.size else 0
        target = create_height_corrected_target(smoothed)
        delta_cm = np.linalg.norm(smoothed - before, axis=2) * 100
        changes.append(delta_cm.ravel())
        prefix = f'{name}_seg{clip["segment_id"]:03d}'
        pose_name, hand_name, data_name = f"{prefix}_target.csv", f"{prefix}_hands_target.csv", f"{prefix}_data.npz"
        export_unity_csv(target, destination / pose_name, visibility=np.nan_to_num(visibility))
        hand_rows = export_segment_hands(hand_data, frames, target, destination / hand_name)
        np.savez_compressed(
            destination / data_name, frame_numbers=frames, before=before, coordinates=smoothed,
            target=target, visibility=visibility, interpolated=interpolated, outliers=outliers,
            effective_window=np.int64(effective), polyorder=np.int64(polyorder),
            smoothing_windows=smoothing_windows, **quality_masks,
        )
        clips.append({
            "segment_id": clip["segment_id"], "source_start_frame": int(frames[0]),
            "source_end_frame": int(frames[-1]), "frames": len(frames),
            "applied": bool(effective), "effective_window": effective,
            "skip_reason": None if effective else "too short for this polynomial order",
            "mean_change_cm": float(delta_cm.mean()), "max_change_cm": float(delta_cm.max()),
            "second_difference_rms_before_cm": second_difference_rms_cm(before),
            "second_difference_rms_after_cm": second_difference_rms_cm(smoothed),
            "hand_rows": hand_rows, "files": [pose_name, hand_name, data_name],
            "smoothed_samples": int((smoothing_windows > 0).sum()),
            "training_valid_frames": int(quality_masks.get("training_valid", np.ones(len(frames), dtype=bool)).sum()),
        })
    all_changes = np.concatenate(changes) if changes else np.empty(0)
    result = {
        "video": name, "source": str(source), "input_manifest": str(manifest_path.resolve()),
        "method": "Savitzky-Golay", "window_length": window_length, "polyorder": polyorder,
        "fps": upstream.get("fps"), "window_units": "frames",
        "comparison": "coordinates after visibility/outlier processing, before ground-height correction",
        "gap_policy": "each upstream clip is filtered independently; excluded gaps remain excluded",
        "joint_gap_policy": "only usable runs are filtered; unresolved preview measurements remain unchanged",
        "training_valid_frames": upstream.get("training_valid_frames", upstream["retained_frames"]),
        "training_segments": upstream.get("training_segments", []),
        "visibility_policy": upstream.get("policy", "strict"),
        "retained_frames": sum(c["frames"] for c in clips),
        "applied_segments": sum(c["applied"] for c in clips),
        "skipped_segments": sum(not c["applied"] for c in clips),
        "mean_change_cm": float(all_changes.mean()) if all_changes.size else 0.0,
        "max_change_cm": float(all_changes.max()) if all_changes.size else 0.0,
        "metric_note": "coordinate change and second differences are not errors against ground truth",
        "segments": clips,
    }
    manifest_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    current_files = {f for clip in clips for f in clip["files"]}
    for filename in previous_files:
        if (filename not in current_files and Path(filename).name == filename
                and filename.startswith(f"{name}_seg")):
            old_path = destination / filename
            if old_path.is_file():
                old_path.unlink()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "processed" / "visibility")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "smoothing")
    parser.add_argument("--window-length", type=int, default=7)
    parser.add_argument("--polyorder", type=int, default=2)
    args = parser.parse_args()
    try:
        smooth_pose_sequence(np.empty((0, 33, 3)), window_length=args.window_length, polyorder=args.polyorder)
    except ValueError as error:
        parser.error(str(error))
    manifests = sorted(args.input_dir.glob("*/manifest.json"))
    if not manifests:
        parser.error("No visibility manifests found; run p1_3_visibility_processing.py first")
    results = [process_video(p, args.output_dir, window_length=args.window_length, polyorder=args.polyorder) for p in manifests]
    summary = [{key: r[key] for key in (
        "video", "retained_frames", "applied_segments", "skipped_segments", "mean_change_cm", "max_change_cm",
    )} for r in results]
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
