import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p1_2_post_processing import OUTLIER_OPTIONS, create_height_corrected_target, export_unity_csv
from utils.visibility_gaps import load_pose_timeline, repair_visibility_gaps, true_runs
from utils.role_visibility import analyze_role_visibility, clean_usable_runs, CORE_JOINTS, BOXING_JOINTS, LEG_JOINTS

HAND_COLUMNS = ["frame", "hand_id", "landmark", "x", "y", "z", "handedness_score"]


def export_segment_hands(hand_data, frames, target, destination, *, clamp_y=True):
    """Attach observed hand shapes to repaired body wrists on matching frames.

    Handedness score is a side-classification score, not joint visibility. Missing
    hand detections are left absent; this stage repairs the 33 body landmarks.
    """
    hands = pd.DataFrame(hand_data, columns=HAND_COLUMNS)
    hands = hands[hands["frame"].isin(frames)].copy()
    rows = []
    frame_map = {int(source): local for local, source in enumerate(frames)}
    for (source, side), group in hands.groupby(["frame", "hand_id"], sort=True):
        ids = group["landmark"].to_numpy()
        # Only export complete, finite hands with a known left/right assignment.
        if (side not in (0, 1) or len(group) != 21 or set(ids) != set(range(21))
                or not np.isfinite(group[["x", "y", "z", "handedness_score"]]).all().all()):
            continue
        group = group.sort_values("landmark")
        local = frame_map[int(source)]
        positions = group[["x", "y", "z"]].to_numpy()
        positions = positions - positions[0] + target[local, 15 if side == 0 else 16]
        if clamp_y:
            positions[:, 1] = np.maximum(positions[:, 1], 0)
        for joint, position, score in zip(group["landmark"], positions, group["handedness_score"]):
            rows.append([local, int(side), int(joint), *position, score])
    pd.DataFrame(rows, columns=HAND_COLUMNS).to_csv(destination, index=False)
    return len(rows)


def process_file(path, output_root, *, visibility_threshold=None, max_gap_frames=3,
                 policy="roles", core_threshold=0.5, arm_threshold=0.4,
                 leg_threshold=0.4, auxiliary_threshold=0.5, bone_tolerance=0.35):
    path = Path(path)
    timeline = load_pose_timeline(path)
    if policy not in ("roles", "strict"):
        raise ValueError("policy must be roles or strict")
    # Explicit legacy scalar thresholds preserve the previous strict API.
    if policy == "strict" or visibility_threshold is not None:
        policy = "strict"
        visibility_threshold = 0.5 if visibility_threshold is None else visibility_threshold
        thresholds = np.full(33, visibility_threshold)
        repair = repair_visibility_gaps(timeline.coordinates, timeline.visibility,
                                        visibility_threshold=visibility_threshold,
                                        max_gap_frames=max_gap_frames)
        preview = repair.coordinates.copy()
        export_segments = repair.segments
        body_valid = repair.segment_ids >= 0
        boxing_valid = body_valid.copy()
        legs_valid = body_valid.copy()
        full_body_valid = body_valid.copy()
        fallback = np.zeros_like(repair.unresolved)
        caution_rejected = np.zeros_like(repair.unresolved)
    else:
        quality = analyze_role_visibility(
            timeline, core_threshold=core_threshold, arm_threshold=arm_threshold,
            leg_threshold=leg_threshold, auxiliary_threshold=auxiliary_threshold,
            max_gap_frames=max_gap_frames, bone_tolerance=bone_tolerance,
        )
        repair, preview, thresholds = quality.repair, quality.coordinates, quality.thresholds
        export_segments, body_valid = quality.segments, quality.body_valid
        boxing_valid, legs_valid = quality.boxing_valid, quality.legs_valid
        full_body_valid, fallback = quality.full_body_valid, quality.fallback
        caution_rejected = quality.caution_rejected
    usable = ~repair.unresolved
    destination = Path(output_root) / path.stem
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    previous_exports = []
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_exports = [filename for s in previous.get("segments", []) for filename in s["files"]]

    with np.load(path, allow_pickle=False) as saved:
        hands = saved["hand_data"].copy() if "hand_data" in saved else np.empty((0, 7))

    segments = []
    all_cleaned = np.full_like(repair.coordinates, np.nan)
    all_outliers = np.zeros_like(repair.interpolated)
    segment_ids = np.full(len(timeline.frames), -1, dtype=int)
    for segment_id, (start, stop) in enumerate(export_segments):
        frames = timeline.frames[start:stop]
        segment = preview[start:stop]
        segment_ids[start:stop] = segment_id
        # Optional unresolved measurements stay flagged and never become filter
        # anchors. Each reliable/repaired joint run is processed independently.
        cleaned, outliers = clean_usable_runs(segment, usable[start:stop], frames, **OUTLIER_OPTIONS)
        target = create_height_corrected_target(cleaned)
        all_cleaned[start:stop] = cleaned
        all_outliers[start:stop] = outliers
        # Missing detections have no measured visibility. Keep their score 0;
        # measured low scores stay unchanged even when coordinates were repaired.
        visibility = np.nan_to_num(timeline.visibility[start:stop], nan=0.0, posinf=0.0, neginf=0.0)
        prefix = f"{path.stem}_seg{segment_id:03d}"
        pose_name = f"{prefix}_target.csv"
        hand_name = f"{prefix}_hands_target.csv"
        data_name = f"{prefix}_data.npz"
        export_unity_csv(target, destination / pose_name, visibility=visibility)
        hand_rows = export_segment_hands(hands, frames, target, destination / hand_name)
        np.savez_compressed(
            destination / data_name, frame_numbers=frames, coordinates=cleaned, target=target,
            visibility=timeline.visibility[start:stop], interpolated=repair.interpolated[start:stop],
            outliers=outliers, usable=usable[start:stop], unresolved=repair.unresolved[start:stop],
            fallback=fallback[start:stop], training_valid=boxing_valid[start:stop],
            legs_valid=legs_valid[start:stop], full_body_valid=full_body_valid[start:stop],
            caution_rejected=caution_rejected[start:stop],
        )
        segments.append({
            "segment_id": segment_id, "source_start_frame": int(frames[0]),
            "source_end_frame": int(frames[-1]), "frames": len(frames),
            "interpolated_samples": int(repair.interpolated[start:stop].sum()),
            "outlier_samples": int(outliers.sum()), "hand_rows": hand_rows,
            "training_valid_frames": int(boxing_valid[start:stop].sum()),
            "fallback_samples": int(fallback[start:stop].sum()),
            "files": [pose_name, hand_name, data_name],
        })

    low_visibility = timeline.present & np.isfinite(timeline.visibility) & (timeline.visibility < thresholds)
    missing_coordinates = ~np.isfinite(timeline.coordinates).all(axis=2)
    np.savez_compressed(
        destination / "quality.npz", frame_numbers=timeline.frames,
        raw=timeline.coordinates, visibility=timeline.visibility, present=timeline.present,
        reliable=repair.reliable, low_visibility=low_visibility,
        interpolated=repair.interpolated, unresolved=repair.unresolved,
        repaired=repair.coordinates, cleaned=all_cleaned, outliers=all_outliers,
        segment_ids=segment_ids, body_valid=body_valid, training_valid=boxing_valid & (segment_ids >= 0),
        legs_valid=legs_valid, full_body_valid=full_body_valid, usable=usable,
        fallback=fallback, caution_rejected=caution_rejected, thresholds=thresholds,
    )
    retained = segment_ids >= 0
    training_valid = boxing_valid & retained
    manifest = {
        "source": str(path.resolve()), "video": path.stem,
        "policy": policy, "visibility_threshold": visibility_threshold, "max_gap_frames": max_gap_frames,
        "thresholds": thresholds.tolist(), "core_joints": list(CORE_JOINTS),
        "boxing_joints": list(BOXING_JOINTS), "leg_joints": list(LEG_JOINTS),
        "bone_tolerance": bone_tolerance,
        "fps": timeline.fps, "source_duration_known": timeline.duration_known,
        "timeline_note": "full decoded timeline" if timeline.duration_known else
            "legacy file: timeline ends at last detection; trailing missing frames and FPS may be unknown",
        "segment_policy": "all 33 joints required" if policy == "strict" else
            "split on core shoulder/hip gaps; preview CSV needs finite measurements for all 33 joints",
        "fallback_policy": "unresolved finite original measurements are preview-only, remain flagged, and are never smoothed",
        "training_policy": "boxing requires usable shoulders, hips, elbows and wrists; use training_valid and training_segments",
        "visibility_policy": "measured scores unchanged; missing score exported as 0; interpolation flagged separately",
        "total_frames": len(timeline.frames), "low_visibility_samples": int(low_visibility.sum()),
        "missing_samples": int((~timeline.present).sum()),
        "nonfinite_coordinate_samples": int((timeline.present & missing_coordinates).sum()),
        "interpolated_samples": int(repair.interpolated.sum()),
        "unresolved_samples": int(repair.unresolved.sum()),
        "caution_rejected_samples": int(caution_rejected.sum()),
        "fallback_samples": int(fallback.sum()), "body_valid_frames": int(body_valid.sum()),
        "training_valid_frames": int(training_valid.sum()),
        "training_valid_percent": float(training_valid.mean() * 100) if len(training_valid) else 0.0,
        "legs_valid_frames": int((legs_valid & retained).sum()),
        "full_body_valid_frames": int((full_body_valid & retained).sum()),
        "retained_frames": int(retained.sum()), "excluded_frames": int((~retained).sum()),
        "retained_percent": float(retained.mean() * 100) if len(retained) else 0.0,
        "excluded_intervals": [
            {"source_start_frame": start, "source_end_frame": stop - 1, "frames": stop - start}
            for start, stop in true_runs(~retained)
        ],
        "segments": segments,
        "training_segments": [
            {"source_start_frame": start, "source_end_frame": stop - 1, "frames": stop - start}
            for start, stop in true_runs(training_valid)
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Remove only exports listed in the previous generated manifest. Keep all
    # unrelated files and earlier processing stages. Avoid stale selectable clips.
    current_exports = {filename for s in segments for filename in s["files"]}
    for filename in previous_exports:
        if filename not in current_exports and Path(filename).name == filename:
            old_path = destination / filename
            if old_path.is_file() and filename.startswith(f"{path.stem}_seg"):
                old_path.unlink()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "raw_keypoints")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "visibility")
    parser.add_argument("--policy", choices=("roles", "strict"), default="roles")
    parser.add_argument("--visibility-threshold", type=float, default=None, help="Legacy strict threshold for all 33 joints")
    parser.add_argument("--core-threshold", type=float, default=0.5)
    parser.add_argument("--arm-threshold", type=float, default=0.4)
    parser.add_argument("--leg-threshold", type=float, default=0.4)
    parser.add_argument("--auxiliary-threshold", type=float, default=0.5)
    parser.add_argument("--bone-tolerance", type=float, default=0.35)
    parser.add_argument("--max-gap-frames", type=int, default=3)
    args = parser.parse_args()
    if args.max_gap_frames < 0:
        parser.error("max gap frames must be >= 0")
    paths = sorted(args.input_dir.glob("*.npz"))
    if not paths:
        parser.error(f"No raw .npz files in {args.input_dir}")
    try:
        manifests = [process_file(p, args.output_dir, visibility_threshold=args.visibility_threshold,
                                  max_gap_frames=args.max_gap_frames, policy=args.policy,
                                  core_threshold=args.core_threshold, arm_threshold=args.arm_threshold,
                                  leg_threshold=args.leg_threshold, auxiliary_threshold=args.auxiliary_threshold,
                                  bone_tolerance=args.bone_tolerance) for p in paths]
    except ValueError as error:
        parser.error(str(error))
    summary = [{key: m[key] for key in (
        "video", "total_frames", "low_visibility_samples", "interpolated_samples",
        "retained_frames", "excluded_frames", "retained_percent", "training_valid_frames",
        "training_valid_percent", "caution_rejected_samples", "fallback_samples",
    )} | {"segments": len(m["segments"])} for m in manifests]
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
