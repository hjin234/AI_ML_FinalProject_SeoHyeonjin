"""Savitzky–Golay smoothing of one complete, consecutive body-pose clip."""

import numpy as np
from scipy.signal import savgol_filter
from utils.visibility_gaps import true_runs


def smooth_pose_sequence(motion, frame_numbers=None, *, window_length=5, polyorder=2):
    """Return (smoothed copy, effective window); window 0 means unchanged.

    Apply independently to every joint/coordinate along time (axis 0). This is
    an offline centered filter; boundaries use a local polynomial fit. Never
    join separate clips or extrapolate missing/nonfinite poses. Short clips use
    a smaller odd window only if it still exceeds polyorder + 1; otherwise they
    are copied unchanged. Window sizes are frames, not seconds.
    """
    motion = np.asarray(motion, dtype=float)
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError("motion must have shape (T, 33, 3)")
    if not np.isfinite(motion).all():
        raise ValueError("motion contains NaN or Inf; repair/split gaps before smoothing")
    if (not isinstance(window_length, (int, np.integer)) or window_length < 3
            or window_length % 2 != 1):
        raise ValueError("window_length must be an odd integer >= 3")
    if (not isinstance(polyorder, (int, np.integer)) or polyorder < 0
            or polyorder >= window_length - 1):
        raise ValueError("polyorder must be >= 0 and less than window_length - 1")
    if frame_numbers is not None:
        frames = np.asarray(frame_numbers)
        if (frames.shape != (len(motion),) or not np.isfinite(frames).all()
                or np.any(frames != np.floor(frames)) or np.any(np.diff(frames) != 1)):
            raise ValueError("frame_numbers must contain consecutive integer source frames")
    effective = min(window_length, len(motion) if len(motion) % 2 else len(motion) - 1)
    if effective <= polyorder + 1:
        return motion.copy(), 0
    smoothed = savgol_filter(motion, effective, polyorder, axis=0, mode="interp")
    return smoothed, int(effective)


def smooth_usable_runs(motion, usable, frame_numbers=None, *, window_length=5, polyorder=2):
    """Smooth valid runs per joint, leaving unresolved preview values untouched."""
    # Reuse full input/parameter checks without using this whole-clip result.
    # Individual filtering below must never cross an unusable joint interval.
    motion = np.asarray(motion, dtype=float)
    smooth_pose_sequence(motion[:0], window_length=window_length, polyorder=polyorder)
    if not np.isfinite(motion).all():
        raise ValueError("motion contains NaN or Inf")
    frames = np.arange(len(motion)) if frame_numbers is None else np.asarray(frame_numbers)
    if (frames.shape != (len(motion),) or not np.isfinite(frames).all()
            or np.any(frames != np.floor(frames)) or np.any(np.diff(frames) != 1)):
        raise ValueError("frame_numbers must contain consecutive integer source frames")
    usable = np.asarray(usable, dtype=bool)
    if usable.shape != motion.shape[:2]:
        raise ValueError("usable must match (T, 33)")
    result = motion.copy()
    windows = np.zeros(usable.shape, dtype=int)
    for joint in range(33):
        for start, stop in true_runs(usable[:, joint]):
            length = stop - start
            effective = min(window_length, length if length % 2 else length - 1)
            if effective <= polyorder + 1:
                continue
            result[start:stop, joint] = savgol_filter(
                motion[start:stop, joint], effective, polyorder, axis=0, mode="interp",
            )
            windows[start:stop, joint] = effective
    return result, windows
