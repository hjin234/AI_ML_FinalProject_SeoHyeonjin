"""Role-specific body continuity and boxing/leg quality without hiding gaps."""

from dataclasses import dataclass

import numpy as np

from utils.temporal_outliers import remove_temporal_outliers
from utils.visibility_gaps import GapRepair, repair_visibility_gaps, true_runs

CORE_JOINTS = (11, 12, 23, 24)
ARM_JOINTS = (13, 14, 15, 16)
LEG_JOINTS = (25, 26, 27, 28)
BOXING_JOINTS = CORE_JOINTS + ARM_JOINTS
ARM_BONES = ((11, 13), (13, 15), (12, 14), (14, 16))


@dataclass
class RoleQuality:
    repair: GapRepair
    thresholds: np.ndarray
    caution_rejected: np.ndarray
    coordinates: np.ndarray
    fallback: np.ndarray
    body_valid: np.ndarray
    boxing_valid: np.ndarray
    legs_valid: np.ndarray
    full_body_valid: np.ndarray
    export_valid: np.ndarray
    segments: list


def caution_rejections(coordinates, visibility, *, arm_threshold=0.4,
                       trusted_threshold=0.5, bone_tolerance=0.35):
    """Reject suspicious 0.4–0.5 arm samples before short-gap interpolation.

    Motion uses the existing short-spike heuristic (not a hard speed cap).
    Bone lengths are calibrated only from >=5 high-confidence samples; reject
    deviations exceeding both 35% and 3cm. No calibration means no bone verdict.
    These conservative checks do not prove that a pose is physically correct.
    """
    finite = np.isfinite(coordinates).all(axis=2)
    caution = np.zeros(visibility.shape, dtype=bool)
    caution[:, ARM_JOINTS] = ((visibility[:, ARM_JOINTS] >= arm_threshold)
                             & (visibility[:, ARM_JOINTS] < trusted_threshold))
    rejected = np.zeros_like(caution)
    for joint in ARM_JOINTS:
        for start, stop in true_runs(finite[:, joint]):
            _, spikes = remove_temporal_outliers(coordinates[start:stop, joint:joint + 1])
            rejected[start:stop, joint] |= spikes[:, 0] & caution[start:stop, joint]
    for parent, child in ARM_BONES:
        lengths = np.linalg.norm(coordinates[:, child] - coordinates[:, parent], axis=1)
        trusted = (finite[:, parent] & finite[:, child]
                   & (visibility[:, parent] >= trusted_threshold)
                   & (visibility[:, child] >= trusted_threshold))
        if trusted.sum() < 5:
            continue
        reference = np.median(lengths[trusted])
        if reference <= 1e-6:
            continue
        abnormal = np.abs(lengths - reference) > max(reference * bone_tolerance, 0.03)
        rejected[:, parent] |= abnormal & caution[:, parent]
        rejected[:, child] |= abnormal & caution[:, child]
    return rejected


def analyze_role_visibility(timeline, *, core_threshold=0.5, arm_threshold=0.4,
                            leg_threshold=0.4, auxiliary_threshold=0.5,
                            max_gap_frames=3, bone_tolerance=0.35):
    values = np.array([core_threshold, arm_threshold, leg_threshold, auxiliary_threshold])
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("role thresholds must lie in [0, 1]")
    if not np.isfinite(bone_tolerance) or bone_tolerance <= 0:
        raise ValueError("bone_tolerance must be positive")
    thresholds = np.full(33, auxiliary_threshold)
    thresholds[list(CORE_JOINTS)] = core_threshold
    thresholds[list(ARM_JOINTS)] = arm_threshold
    thresholds[list(LEG_JOINTS)] = leg_threshold
    rejected = caution_rejections(timeline.coordinates, timeline.visibility,
                                   arm_threshold=arm_threshold, bone_tolerance=bone_tolerance)
    repair = repair_visibility_gaps(
        timeline.coordinates, timeline.visibility, visibility_threshold=thresholds,
        max_gap_frames=max_gap_frames, required_joints=CORE_JOINTS, rejected=rejected,
    )
    body_valid = repair.segment_ids >= 0
    usable = ~repair.unresolved
    boxing_valid = body_valid & usable[:, BOXING_JOINTS].all(axis=1)
    legs_valid = body_valid & usable[:, CORE_JOINTS + LEG_JOINTS].all(axis=1)
    full_body_valid = body_valid & usable.all(axis=1)
    # Keep measured coordinates for unresolved joints as an explicitly flagged
    # preview fallback. Never invent positions for genuinely missing joints.
    fallback = repair.unresolved & np.isfinite(timeline.coordinates).all(axis=2)
    preview = repair.coordinates.copy()
    preview[fallback] = timeline.coordinates[fallback]
    export_valid = body_valid & np.isfinite(preview).all(axis=(1, 2))
    return RoleQuality(repair, thresholds, rejected, preview, fallback, body_valid,
                       boxing_valid, legs_valid, full_body_valid, export_valid,
                       true_runs(export_valid))


def clean_usable_runs(coordinates, usable, frames, **options):
    """Filter each usable joint run independently; leave fallback values alone."""
    cleaned = coordinates.copy()
    outliers = np.zeros(usable.shape, dtype=bool)
    for joint in range(33):
        for start, stop in true_runs(usable[:, joint]):
            filtered, mask = remove_temporal_outliers(
                coordinates[start:stop, joint:joint + 1], frames[start:stop], **options,
            )
            cleaned[start:stop, joint] = filtered[:, 0]
            outliers[start:stop, joint] = mask[:, 0]
    return cleaned, outliers
