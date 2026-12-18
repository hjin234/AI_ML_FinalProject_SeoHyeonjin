"""Conservative flat-floor contact inference for pelvis-relative 3D poses.

Local foot motion is only a heuristic: an absolute root trajectory is required
to identify real flight/jump height. Unsupported frames hold the last inferred
root height and remain explicitly invalid; no landmark coordinates are clamped.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class GroundResult:
    target: np.ndarray
    root_height: np.ndarray
    contacts: np.ndarray
    candidates: np.ndarray
    sole_landmarks: np.ndarray
    sole_y: np.ndarray
    sole_clearance: np.ndarray
    height_valid: np.ndarray
    height_source: np.ndarray
    airborne: np.ndarray


def correct_ground_contact(
    coordinates, usable, visibility, frame_numbers=None, *,
    foot_visibility=0.5, enter_height=0.04, exit_height=0.08,
    enter_step=0.02, exit_step=0.04, enter_frames=3, exit_frames=2,
    height_alpha=0.65, max_height_step=0.03, reacquire_height=0.08,
    absolute_root_height=None,
):
    """Return contact diagnostics and a common Y translation of every joint.

    Sole candidates: left heel/toe 29/31, right heel/toe 30/32. Height and step
    thresholds are meters and meters per SOURCE FRAME, respectively. States
    reset on source-frame gaps. There is no horizontal foot lock or leg IK.

    Without absolute_root_height, infer support from the lower usable foot,
    slow local motion, confidence and temporal persistence. During lost support,
    hold height and reject reacquisition far from that last support height.
    Simultaneous foot motion can still be ambiguous in pelvis-relative data.

    With an absolute root-Y trajectory, use actual foot height/displacement for
    contact inference and preserve that root trajectory, including airborne
    frames. Source codes: 0 unknown, 1 support, 2 held, 3 supplied, 4 warmup seed.
    """
    xyz = np.asarray(coordinates, dtype=float)
    usable = np.asarray(usable, dtype=bool)
    visibility = np.asarray(visibility, dtype=float)
    if xyz.ndim != 3 or xyz.shape[1:] != (33, 3) or not np.isfinite(xyz).all():
        raise ValueError("coordinates must be finite with shape (T, 33, 3)")
    if usable.shape != xyz.shape[:2] or visibility.shape != xyz.shape[:2]:
        raise ValueError("usable and visibility must have shape (T, 33)")
    values = np.array([foot_visibility, enter_height, exit_height, enter_step,
                       exit_step, height_alpha, max_height_step, reacquire_height])
    if (not np.isfinite(values).all() or not 0 <= foot_visibility <= 1
            or not 0 < enter_height < exit_height or not 0 < enter_step < exit_step
            or not 0 < height_alpha <= 1 or max_height_step <= 0 or reacquire_height <= 0):
        raise ValueError("invalid contact/height thresholds")
    if any(not isinstance(v, (int, np.integer)) or v < 1 for v in (enter_frames, exit_frames)):
        raise ValueError("enter_frames and exit_frames must be positive integers")
    n = len(xyz)
    frames = np.arange(n) if frame_numbers is None else np.asarray(frame_numbers)
    if (frames.shape != (n,) or not np.isfinite(frames).all()
            or np.any(frames != np.floor(frames)) or np.any(np.diff(frames) <= 0)):
        raise ValueError("frame_numbers must be strictly increasing integer source IDs")
    supplied = absolute_root_height is not None
    root_input = np.asarray(absolute_root_height, dtype=float) if supplied else np.zeros(n)
    if root_input.shape != (n,) or not np.isfinite(root_input).all():
        raise ValueError("absolute_root_height must be finite with shape (T,)")

    ids = np.full((n, 2), -1, dtype=int)
    sole = np.full((n, 2, 3), np.nan)
    for side, joints in enumerate(((29, 31), (30, 32))):
        for t in range(n):
            valid = [j for j in joints if usable[t, j] and np.isfinite(visibility[t, j])
                     and visibility[t, j] >= foot_visibility]
            if valid:
                joint = min(valid, key=lambda j: xyz[t, j, 1])
                ids[t, side] = joint
                sole[t, side] = xyz[t, joint]
    root = np.zeros(n)
    contacts = np.zeros((n, 2), dtype=bool)
    candidates = np.zeros((n, 2), dtype=bool)
    height_valid = np.zeros(n, dtype=bool)
    source = np.zeros(n, dtype=np.uint8)
    airborne = np.zeros(n, dtype=bool)
    active = np.zeros(2, dtype=bool)
    on_count, off_count = np.zeros(2, dtype=int), np.zeros(2, dtype=int)
    last_height = None
    block_start = 0
    for t in range(n):
        reset = t == 0 or frames[t] - frames[t - 1] != 1
        if reset:
            active[:] = False
            on_count[:] = off_count[:] = 0
            last_height = None
            block_start = t
        valid = ids[t] >= 0
        step = np.full(2, np.inf)
        for side in range(2):
            if not valid[side]:
                continue
            if reset:
                step[side] = 0
            else:
                # Use matching physical points, so heel-to-toe selection changes
                # cannot create a fictitious motion step.
                shared = [j for j in ((29, 31) if side == 0 else (30, 32))
                          if usable[t, j] and usable[t - 1, j]
                          and np.isfinite(visibility[t, j]) and np.isfinite(visibility[t - 1, j])
                          and min(visibility[t, j], visibility[t - 1, j]) >= foot_visibility]
                if shared:
                    tracked = [ids[t, side]] if ids[t, side] in shared else shared
                    displacements = xyz[t, tracked] - xyz[t - 1, tracked]
                    if supplied:
                        displacements[:, 1] += root_input[t] - root_input[t - 1]
                    step[side] = np.median(np.linalg.norm(displacements, axis=1))
        if supplied:
            height_above = sole[t, :, 1] + root_input[t]
        elif valid.any():
            height_above = sole[t, :, 1] - np.min(sole[t, valid, 1])
        else:
            height_above = np.full(2, np.nan)
        enter = valid & (np.abs(height_above) <= enter_height) & (step <= enter_step)
        keep = valid & (np.abs(height_above) <= exit_height) & (step <= exit_step)
        if not supplied and last_height is not None:
            # A quick simultaneous rise of local feet is ambiguous (e.g. jump
            # or fast crouch). Do not pull those feet down by reacquiring them.
            consistent = np.abs(-sole[t, :, 1] - last_height) <= reacquire_height
            enter &= consistent
            keep &= consistent
        candidates[t] = enter
        for side in range(2):
            if active[side]:
                off_count[side] = 0 if keep[side] else off_count[side] + 1
                if off_count[side] >= exit_frames:
                    active[side] = False
                    on_count[side] = 0
            else:
                on_count[side] = on_count[side] + 1 if enter[side] else 0
                if on_count[side] >= enter_frames:
                    active[side] = True
                    off_count[side] = 0
        supported = active & keep
        if not supplied and supported.any() and valid.any():
            # A reliable but moving foot far below all accepted supports makes
            # the support plane ambiguous. Hold height instead of lowering the
            # whole body to a higher foot and increasing floor penetration.
            if np.min(sole[t, supported, 1]) - np.min(sole[t, valid, 1]) > enter_height:
                supported[:] = False
        contacts[t] = supported
        if supplied:
            root[t] = root_input[t]
            height_valid[t] = True
            source[t] = 3
            airborne[t] = valid.all() and np.all(height_above > exit_height)
        elif supported.any():
            # Minimum common translation that puts every accepted support sole
            # on/above the floor. Confidence already gates support membership.
            desired = np.max(-sole[t, supported, 1])
            if last_height is None:
                last_height = float(desired)
                # Offline initialization: place preceding warmup frames at this
                # one seed height, but keep their height-valid flags False.
                root[block_start:t] = last_height
                source[block_start:t] = 4
            else:
                last_height += float(np.clip(height_alpha * (desired - last_height),
                                             -max_height_step, max_height_step))
            root[t] = last_height
            height_valid[t] = True
            source[t] = 1
        elif last_height is not None:
            root[t] = last_height
            source[t] = 2
        # Else unknown height remains 0, explicitly invalid, without snapping.
    target = xyz.copy()
    target[:, :, 1] += root[:, None]
    return GroundResult(target, root, contacts, candidates, ids, sole[:, :, 1],
                        sole[:, :, 1] + root[:, None], height_valid, source, airborne)
