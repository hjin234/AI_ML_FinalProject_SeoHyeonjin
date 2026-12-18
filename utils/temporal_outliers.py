"""Conservative removal of short spikes from 3D landmark trajectories."""

import numpy as np


def remove_temporal_outliers(
    motion,
    frame_numbers=None,
    *,
    window_radius=5,
    threshold_scale=6.0,
    min_jump=0.12,
    max_outlier_frames=2,
    return_ratio=0.5,
):
    """Return a corrected copy and a (T, J) mask of replaced landmarks.

    Coordinates must be finite and measured in meters. A replacement requires
    large jumps both into and out of a short interval, opposite jump directions,
    and nearby endpoints. Each replaced point must also be far from the linear
    path between those endpoints. The jump threshold is the larger of min_jump
    and the surrounding median step length + threshold_scale * 1.4826 * MAD.

    Original frame numbers prevent interpolation across detection gaps. Sequence
    endpoints, sustained changes, and unflagged coordinates remain unchanged.
    This is a spike heuristic, not a physical validity test: inspect fast motion
    before lowering the thresholds. It does not fill missing/nonfinite data.
    """
    motion = np.asarray(motion, dtype=np.float64)
    if motion.ndim != 3 or motion.shape[2] != 3:
        raise ValueError("motion must have shape (T, J, 3)")
    if not np.isfinite(motion).all():
        raise ValueError("motion contains NaN or Inf; handle missing data first")
    if (not isinstance(window_radius, (int, np.integer)) or window_radius < 1
            or not isinstance(max_outlier_frames, (int, np.integer))
            or max_outlier_frames < 1):
        raise ValueError("window_radius and max_outlier_frames must be positive integers")
    if (not np.isfinite([threshold_scale, min_jump, return_ratio]).all()
            or threshold_scale <= 0 or min_jump <= 0
            or not 0 < return_ratio < 1):
        raise ValueError("thresholds must be positive and 0 < return_ratio < 1")

    n_frames, n_joints, _ = motion.shape
    frames = np.arange(n_frames) if frame_numbers is None else np.asarray(frame_numbers)
    if (frames.shape != (n_frames,) or not np.isfinite(frames).all()
            or np.any(frames != np.floor(frames)) or np.any(np.diff(frames) <= 0)):
        raise ValueError("frame_numbers must be strictly increasing integer frame IDs")

    cleaned = motion.copy()
    replaced = np.zeros((n_frames, n_joints), dtype=bool)
    steps = np.linalg.norm(np.diff(motion, axis=0), axis=2)
    consecutive = np.diff(frames) == 1

    for start in range(1, n_frames - 1):
        # Longer candidates first, so a two-frame spike is corrected together.
        max_length = min(max_outlier_frames, n_frames - start - 1)
        for length in range(max_length, 0, -1):
            stop = start + length  # first good frame after the candidate
            if not consecutive[start - 1:stop].all():
                continue

            left = max(0, start - 1 - window_radius)
            right = min(n_frames - 1, stop + window_radius)
            indices = np.arange(left, right)
            background = ((indices < start - 1) | (indices >= stop))
            background &= consecutive[indices]
            nearby_steps = steps[indices[background]]
            if len(nearby_steps):
                median = np.median(nearby_steps, axis=0)
                mad = np.median(np.abs(nearby_steps - median), axis=0)
                threshold = np.maximum(min_jump, median + threshold_scale * 1.4826 * mad)
            else:
                threshold = np.full(n_joints, min_jump)

            before, after = motion[start - 1], motion[stop]
            entry = motion[start] - before
            exit_ = after - motion[stop - 1]
            entry_size = np.linalg.norm(entry, axis=1)
            exit_size = np.linalg.norm(exit_, axis=1)
            endpoint_distance = np.linalg.norm(after - before, axis=1)
            opposite = np.sum(entry * exit_, axis=1) <= -0.5 * entry_size * exit_size

            weights = np.arange(1, length + 1)[:, None, None] / (length + 1)
            bridge = before[None] + weights * (after - before)[None]
            residual = np.linalg.norm(motion[start:stop] - bridge, axis=2)
            flags = (
                (entry_size > threshold)
                & (exit_size > threshold)
                & opposite
                & (endpoint_distance <= return_ratio * np.minimum(entry_size, exit_size))
                & np.all(residual > threshold[None], axis=0)
                & ~np.any(replaced[start - 1:stop + 1], axis=0)
            )
            cleaned[start:stop, flags] = bridge[:, flags]
            replaced[start:stop, flags] = True

    return cleaned, replaced
