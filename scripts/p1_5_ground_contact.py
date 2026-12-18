import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.p1_2_post_processing import export_unity_csv
from scripts.p1_3_visibility_processing import export_segment_hands
from utils.ground_contact import correct_ground_contact
from utils.visibility_gaps import true_runs

DEFAULT_OPTIONS = dict(
    foot_visibility=0.5, enter_height=0.04, exit_height=0.08,
    enter_step=0.02, exit_step=0.04, enter_frames=3, exit_frames=2,
    height_alpha=0.65, max_height_step=0.03, reacquire_height=0.08,
)


def process_video(manifest_path, output_root, **overrides):
    manifest_path = Path(manifest_path)
    upstream = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = upstream["video"]
    destination = Path(output_root) / name
    if destination.resolve() == manifest_path.parent.resolve():
        raise ValueError("ground-contact output must be separate from smoothing input")
    options = DEFAULT_OPTIONS | overrides
    # Validate options even when a video has no exported poses.
    correct_ground_contact(np.empty((0, 33, 3)), np.empty((0, 33), bool),
                           np.empty((0, 33)), **options)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_out = destination / "manifest.json"
    previous_files = []
    if manifest_out.exists():
        previous = json.loads(manifest_out.read_text(encoding="utf-8"))
        previous_files = [f for clip in previous.get("segments", []) for f in clip["files"]]
    with np.load(upstream["source"], allow_pickle=False) as source:
        hand_data = source["hand_data"].copy() if "hand_data" in source else np.empty((0, 7))

    clips = []
    for clip in upstream["segments"]:
        data_files = [f for f in clip["files"] if f.endswith("_data.npz")]
        if len(data_files) != 1 or Path(data_files[0]).name != data_files[0]:
            raise ValueError("each clip must have one local _data.npz")
        with np.load(manifest_path.parent / data_files[0], allow_pickle=False) as data:
            coordinates, frames = data["coordinates"].copy(), data["frame_numbers"].copy()
            visibility, previous_target = data["visibility"].copy(), data["target"].copy()
            quality = {key: data[key].copy() for key in (
                "usable", "unresolved", "fallback", "training_valid", "legs_valid",
                "full_body_valid", "caution_rejected", "interpolated", "outliers", "smoothing_windows",
            ) if key in data}
        usable = quality.get("usable", np.isfinite(coordinates).all(axis=2))
        result = correct_ground_contact(coordinates, usable, visibility, frames, **options)
        ground_training_valid = quality.get("training_valid", np.ones(len(frames), bool)) & result.height_valid
        prefix = f'{name}_seg{clip["segment_id"]:03d}'
        pose_name, hand_name, data_name = f"{prefix}_target.csv", f"{prefix}_hands_target.csv", f"{prefix}_data.npz"
        export_unity_csv(result.target, destination / pose_name, visibility=np.nan_to_num(visibility))
        hand_rows = export_segment_hands(hand_data, frames, result.target, destination / hand_name, clamp_y=False)
        diagnostics = asdict(result)
        diagnostics.pop("target")
        # Body and hands are translated together; no per-joint floor clipping.
        np.savez_compressed(
            destination / data_name, coordinates=coordinates, target=result.target,
            previous_target=previous_target, frame_numbers=frames, visibility=visibility,
            ground_training_valid=ground_training_valid, **quality, **diagnostics,
        )
        clearances = result.sole_clearance[result.contacts]
        clips.append({
            "segment_id": clip["segment_id"], "source_start_frame": int(frames[0]),
            "source_end_frame": int(frames[-1]), "frames": len(frames),
            "supported_frames": int(result.contacts.any(axis=1).sum()),
            "left_only_frames": int((result.contacts[:, 0] & ~result.contacts[:, 1]).sum()),
            "right_only_frames": int((result.contacts[:, 1] & ~result.contacts[:, 0]).sum()),
            "both_support_frames": int(result.contacts.all(axis=1).sum()),
            "height_uncertain_frames": int((~result.height_valid).sum()),
            "ground_training_valid_frames": int(ground_training_valid.sum()),
            "ground_training_segments": [
                {"source_start_frame": int(frames[a]), "source_end_frame": int(frames[b - 1]), "frames": b - a}
                for a, b in true_runs(ground_training_valid)
            ],
            "held_height_frames": int((result.height_source == 2).sum()),
            "support_clearance_rms_cm": float(np.sqrt(np.mean(clearances ** 2)) * 100) if clearances.size else None,
            "max_height_step_cm": float(np.max(np.abs(np.diff(result.root_height))) * 100) if len(frames) > 1 else 0.0,
            "hand_rows": hand_rows, "files": [pose_name, hand_name, data_name],
        })
    manifest = {
        "video": name, "source": upstream["source"], "input_manifest": str(manifest_path.resolve()),
        "method": "visibility-gated sole contact with hysteresis and common Y translation",
        "assumption": "static flat floor at Y=0; pelvis-relative input",
        "options": options, "step_units": "meters per source frame; no assumed FPS",
        "fps": upstream.get("fps"), "absolute_root_available": False,
        "limitation": "contact is heuristic; absolute jump height/flight cannot be recovered from these inputs",
        "uncertain_policy": "hold last inferred root height; mark height_valid=False; no forced foot snap",
        "height_source_codes": {"0": "unknown", "1": "support", "2": "held", "3": "supplied absolute root", "4": "warmup seed"},
        "clamp_policy": "no body/hand coordinate clipping; all pose joints share one Y translation",
        "horizontal_foot_lock": False,
        "retained_frames": sum(c["frames"] for c in clips),
        "supported_frames": sum(c["supported_frames"] for c in clips),
        "height_uncertain_frames": sum(c["height_uncertain_frames"] for c in clips),
        "training_valid_frames": upstream.get("training_valid_frames", 0),
        "training_segments": upstream.get("training_segments", []),
        "ground_training_valid_frames": sum(c["ground_training_valid_frames"] for c in clips),
        "ground_training_segments": [s for c in clips for s in c["ground_training_segments"]],
        "ground_training_policy": "source training_valid AND height_valid; source quality masks are preserved",
        "segments": clips,
    }
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    current = {f for clip in clips for f in clip["files"]}
    for filename in previous_files:
        if filename not in current and Path(filename).name == filename and filename.startswith(f"{name}_seg"):
            old = destination / filename
            if old.is_file():
                old.unlink()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "processed" / "smoothing")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "ground_contact")
    parser.add_argument("--enter-frames", type=int, default=3)
    parser.add_argument("--exit-frames", type=int, default=2)
    parser.add_argument("--foot-visibility", type=float, default=0.5)
    parser.add_argument("--height-alpha", type=float, default=0.65)
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob("*/manifest.json"))
    if not paths:
        parser.error("No smoothing manifests found; run p1_4_smoothing.py first")
    try:
        results = [process_video(p, args.output_dir, enter_frames=args.enter_frames,
                                 exit_frames=args.exit_frames, foot_visibility=args.foot_visibility,
                                 height_alpha=args.height_alpha) for p in paths]
    except ValueError as error:
        parser.error(str(error))
    summary = [{key: m[key] for key in (
        "video", "retained_frames", "supported_frames", "height_uncertain_frames", "training_valid_frames", "ground_training_valid_frames",
    )} for m in results]
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
