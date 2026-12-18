"""Role thresholds, caution checks, preview fallbacks and learning masks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.p1_3_visibility_processing import process_file
from scripts.p1_4_smoothing import process_video
from utils.role_visibility import analyze_role_visibility
from utils.temporal_smoothing import smooth_usable_runs
from utils.visibility_gaps import PoseTimeline


def timeline(n=25):
    pose = np.zeros((33, 3))
    pose[11], pose[12] = [-.2, .6, 0], [.2, .6, 0]
    pose[13], pose[14] = [-.4, .4, 0], [.4, .4, 0]
    pose[15], pose[16] = [-.6, .2, 0], [.6, .2, 0]
    pose[23], pose[24] = [-.1, 0, 0], [.1, 0, 0]
    pose[25], pose[26] = [-.1, -.4, 0], [.1, -.4, 0]
    pose[27], pose[28] = [-.1, -.8, 0], [.1, -.8, 0]
    pose[31], pose[32] = [-.1, -.8, .1], [.1, -.8, .1]
    raw = np.repeat(pose[None], n, axis=0)
    return PoseTimeline(np.arange(n), raw, np.full((n, 33), .9),
                        np.ones((n, 33), dtype=bool), 30.0, True)


class RoleVisibilityTests(unittest.TestCase):
    def test_long_auxiliary_gap_keeps_body_and_boxing_timeline(self):
        seq = timeline()
        seq.visibility[5:15, 30] = .1
        result = analyze_role_visibility(seq)
        self.assertTrue(result.body_valid.all())
        self.assertTrue(result.boxing_valid.all())
        self.assertEqual(result.segments, [(0, 25)])
        self.assertTrue(result.fallback[5:15, 30].all())
        self.assertTrue(result.repair.unresolved[5:15, 30].all())
        self.assertFalse(result.full_body_valid[5:15].any())
        np.testing.assert_array_equal(result.coordinates, seq.coordinates)

    def test_long_arm_gap_marks_training_invalid_without_splitting_core(self):
        seq = timeline()
        seq.visibility[5:10, 13] = .39
        result = analyze_role_visibility(seq)
        self.assertTrue(result.body_valid.all())
        self.assertFalse(result.boxing_valid[5:10].any())
        self.assertTrue(result.boxing_valid[:5].all())
        self.assertEqual(result.segments, [(0, 25)])

    def test_core_gap_still_splits_body(self):
        seq = timeline()
        seq.visibility[5:10, 11] = .49
        result = analyze_role_visibility(seq)
        self.assertEqual(result.segments, [(0, 5), (10, 25)])
        self.assertFalse(result.body_valid[5:10].any())

    def test_04_boundary_and_high_speed_translation_are_accepted(self):
        seq = timeline()
        seq.visibility[:, 13:17] = .4
        seq.coordinates[:, :, 0] += np.arange(25)[:, None] * .3
        result = analyze_role_visibility(seq)
        self.assertFalse(result.caution_rejected.any())
        self.assertTrue(result.boxing_valid.all())
        self.assertEqual(result.thresholds[11], .5)
        self.assertEqual(result.thresholds[13], .4)
        self.assertEqual(result.thresholds[25], .4)
        self.assertEqual(result.thresholds[30], .5)

    def test_suspicious_caution_sample_is_rejected_then_interpolated(self):
        seq = timeline()
        expected = seq.coordinates[12, 13].copy()
        seq.coordinates[12, 13, 0] -= .5
        seq.visibility[12, 13] = .45
        result = analyze_role_visibility(seq)
        self.assertTrue(result.caution_rejected[12, 13])
        self.assertFalse(result.repair.reliable[12, 13])
        self.assertTrue(result.repair.interpolated[12, 13])
        np.testing.assert_allclose(result.repair.coordinates[12, 13], expected)
        self.assertEqual(seq.visibility[12, 13], .45)

    def test_long_bone_violation_is_not_invented_or_used_for_training(self):
        seq = timeline()
        seq.coordinates[5:10, 13, 0] -= .5
        seq.visibility[5:10, 13] = .45
        result = analyze_role_visibility(seq)
        self.assertTrue(result.caution_rejected[5:10, 13].all())
        self.assertFalse(result.boxing_valid[5:10].any())
        self.assertTrue(result.fallback[5:10, 13].all())

    def test_leg_gap_has_separate_quality_and_missing_coordinates_block_csv(self):
        seq = timeline()
        seq.visibility[5:10, 25] = .2
        result = analyze_role_visibility(seq)
        self.assertTrue(result.boxing_valid.all())
        self.assertFalse(result.legs_valid[5:10].any())
        seq.coordinates[5:10, 30] = np.nan
        result = analyze_role_visibility(seq)
        self.assertTrue(result.body_valid.all())
        self.assertFalse(result.export_valid[5:10].any())
        self.assertFalse(result.fallback[5:10, 30].any())

    def test_smoothing_does_not_cross_unresolved_joint_gaps(self):
        seq = timeline()
        seq.coordinates[:8, 13, 0] = -.4
        seq.coordinates[8:13, 13, 0] = 100
        seq.coordinates[13:, 13, 0] = 10
        usable = np.ones((25, 33), dtype=bool)
        usable[8:13, 13] = False
        smoothed, windows = smooth_usable_runs(seq.coordinates, usable, seq.frames)
        np.testing.assert_allclose(smoothed[:8, 13, 0], -.4, atol=1e-12)
        np.testing.assert_array_equal(smoothed[8:13, 13, 0], 100)
        np.testing.assert_allclose(smoothed[13:, 13, 0], 10, atol=1e-12)
        self.assertFalse(windows[8:13, 13].any())


class RoleExportTests(unittest.TestCase):
    def test_default_exports_preview_and_preserves_training_masks_through_smoothing(self):
        seq = timeline()
        seq.visibility[5:10, 13] = .2
        seq.visibility[10:20, 30] = .1
        rows = [[t, j, *seq.coordinates[t, j], seq.visibility[t, j]]
                for t in range(25) for j in range(33)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "fixture.npz"
            np.savez(source, data=rows, fps=30, frame_count=25)
            result = process_file(source, root / "visibility")
            self.assertEqual(result["policy"], "roles")
            self.assertEqual(result["retained_frames"], 25)
            self.assertEqual(result["training_valid_frames"], 20)
            self.assertEqual([(s["source_start_frame"], s["source_end_frame"]) for s in result["training_segments"]], [(0, 4), (10, 24)])
            with np.load(root / "visibility" / "fixture" / "quality.npz") as q:
                self.assertFalse(q["training_valid"][5:10].any())
                self.assertTrue(q["fallback"][10:20, 30].all())
            smoothed = process_video(root / "visibility" / "fixture" / "manifest.json", root / "smoothing")
            self.assertEqual(smoothed["training_valid_frames"], 20)
            clip = smoothed["segments"][0]
            with np.load(root / "smoothing" / "fixture" / clip["files"][2]) as data:
                self.assertFalse(data["training_valid"][5:10].any())
                self.assertFalse(data["smoothing_windows"][5:10, 13].any())
                np.testing.assert_array_equal(data["before"][data["fallback"]], data["coordinates"][data["fallback"]])
            body = pd.read_csv(root / "smoothing" / "fixture" / clip["files"][0])
            self.assertTrue(np.isfinite(body.to_numpy()).all())
            self.assertEqual(body[(body.frame == 5) & (body.landmark == 13)].visibility.item(), .2)


if __name__ == "__main__":
    unittest.main()
