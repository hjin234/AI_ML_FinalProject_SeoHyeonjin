"""Keep the source timeline and repair only short, bounded visibility gaps."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PoseTimeline:
    frames: np.ndarray
    coordinates: np.ndarray
    visibility: np.ndarray
    present: np.ndarray
    fps: float | None
    duration_known: bool


@dataclass
class GapRepair:
    coordinates: np.ndarray
    reliable: np.ndarray
    interpolated: np.ndarray
    unresolved: np.ndarray
    segment_ids: np.ndarray
    segments: list


def true_runs(mask):
    """Half-open intervals of consecutive True entries in a 1D mask."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def load_pose_timeline(path):
    """Read (frame, landmark, x, y, z, visibility) rows without losing gaps.

    New extraction files include frame_count (actual decoded frames) and fps.
    Legacy files can recover the internal gaps and the prefix before the first
    detection, but cannot identify missing frames after the last detection.
    """
    with np.load(path, allow_pickle=False) as saved:
        rows = np.asarray(saved["data"], dtype=float)
        frame_count = np.asarray(saved["frame_count"]).item() if "frame_count" in saved else None
        fps = float(np.asarray(saved["fps"]).item()) if "fps" in saved else None
    if rows.size == 0:
        rows = np.empty((0, 6))
    if rows.ndim != 2 or rows.shape[1] != 6:
        raise ValueError("data must have six columns: frame, landmark, x, y, z, visibility")
    identifiers = rows[:, :2]
    if (not np.isfinite(identifiers).all() or np.any(identifiers != np.floor(identifiers))
            or np.any(identifiers < 0) or np.any(identifiers[:, 1] >= 33)):
        raise ValueError("frame and landmark IDs must be nonnegative integers; landmark < 33")
    if len(np.unique(identifiers, axis=0)) != len(rows):
        raise ValueError("duplicate (frame, landmark) rows")
    finite_visibility = rows[np.isfinite(rows[:, 5]), 5]
    if np.any((finite_visibility < 0) | (finite_visibility > 1)):
        raise ValueError("visibility must lie in [0, 1]")
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be finite and positive")
    minimum_length = int(rows[:, 0].max()) + 1 if len(rows) else 0
    if frame_count is not None:
        if (not np.isfinite(frame_count) or frame_count != int(frame_count)
                or frame_count < minimum_length):
            raise ValueError("frame_count must be an integer covering all detected frames")
        n_frames = int(frame_count)
    else:
        n_frames = minimum_length

    coordinates = np.full((n_frames, 33, 3), np.nan)
    visibility = np.full((n_frames, 33), np.nan)
    present = np.zeros((n_frames, 33), dtype=bool)
    if len(rows):
        frames, joints = identifiers.astype(int).T
        coordinates[frames, joints] = rows[:, 2:5]
        visibility[frames, joints] = rows[:, 5]
        present[frames, joints] = True
    return PoseTimeline(np.arange(n_frames), coordinates, visibility, present,
                        fps, frame_count is not None)


def repair_visibility_gaps(coordinates, visibility, *, visibility_threshold=0.5,
                           max_gap_frames=3, required_joints=None, rejected=None):
    """Interpolate per joint, then split on unresolved required joints.

    Only finite coordinates with visibility >= threshold are anchors. Gaps at
    sequence boundaries, long gaps, and joints never reliably seen stay NaN.
    A scalar or (33,) threshold is accepted. By default every joint is required.
    Optional joints may remain NaN inside a segment and must keep their masks.
    Original visibility scores are intentionally not increased after repair.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    visibility = np.asarray(visibility, dtype=float)
    if coordinates.ndim != 3 or coordinates.shape[1:] != (33, 3):
        raise ValueError("coordinates must have shape (T, 33, 3)")
    if visibility.shape != coordinates.shape[:2]:
        raise ValueError("visibility must have shape (T, 33)")
    thresholds = np.asarray(visibility_threshold, dtype=float)
    if (thresholds.shape not in ((), (33,)) or not np.isfinite(thresholds).all()
            or np.any((thresholds < 0) | (thresholds > 1))):
        raise ValueError("visibility_threshold must be a scalar or (33,) array in [0, 1]")
    required = np.arange(33) if required_joints is None else np.asarray(required_joints)
    if (required.ndim != 1 or not len(required) or not np.issubdtype(required.dtype, np.integer)
            or np.any((required < 0) | (required >= 33))):
        raise ValueError("required_joints must contain landmark IDs in [0, 32]")
    if not isinstance(max_gap_frames, (int, np.integer)) or max_gap_frames < 0:
        raise ValueError("max_gap_frames must be a nonnegative integer")
    reliable = (np.isfinite(coordinates).all(axis=2) & np.isfinite(visibility)
                & (visibility >= thresholds))
    if rejected is not None:
        rejected = np.asarray(rejected, dtype=bool)
        if rejected.shape != reliable.shape:
            raise ValueError("rejected must match (T, 33)")
        reliable &= ~rejected
    repaired = coordinates.copy()
    repaired[~reliable] = np.nan
    interpolated = np.zeros_like(reliable)
    for joint in range(33):
        for start, stop in true_runs(~reliable[:, joint]):
            if start == 0 or stop == len(coordinates) or stop - start > max_gap_frames:
                continue
            weights = np.arange(1, stop - start + 1)[:, None] / (stop - start + 1)
            repaired[start:stop, joint] = (
                repaired[start - 1, joint]
                + weights * (repaired[stop, joint] - repaired[start - 1, joint])
            )
            interpolated[start:stop, joint] = True
    unresolved = ~np.isfinite(repaired).all(axis=2)
    segments = true_runs(~unresolved[:, required].any(axis=1))
    segment_ids = np.full(len(coordinates), -1, dtype=int)
    for segment_id, (start, stop) in enumerate(segments):
        segment_ids[start:stop] = segment_id
    return GapRepair(repaired, reliable, interpolated, unresolved, segment_ids, segments)
