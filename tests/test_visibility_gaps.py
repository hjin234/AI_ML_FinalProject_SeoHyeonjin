"""Visibility, missing-frame, segment-boundary and Unity export behavior."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.p1_3_visibility_processing import process_file
from utils.visibility_gaps import load_pose_timeline, repair_visibility_gaps


def fixture(n=20):
    coordinates = np.zeros((n, 33, 3))
    coordinates[:, :, 0] = np.arange(n)[:, None] * 0.01
    coordinates[:, :, 1] = 0.8
    coordinates[:, [31, 32], 1] = 0
    return coordinates, np.full((n, 33), 0.9)


def rows_for(coordinates, visibility, skip_frames=()):
    return np.array([
        [t, joint, *coordinates[t, joint], visibility[t, joint]]
        for t in range(len(coordinates)) if t not in skip_frames for joint in range(33)
    ], dtype=float).reshape(-1, 6)


class VisibilityRepairTests(unittest.TestCase):
    def test_short_low_visibility_gap_is_interpolated_and_scores_are_preserved(self):
        expected, visibility = fixture()
        raw = expected.copy()
        raw[5:8, 15] = [10, 10, 10]
        visibility[5:8, 15] = 0.2
        original = raw.copy()
        result = repair_visibility_gaps(raw, visibility)
        np.testing.assert_allclose(result.coordinates, expected)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_array_equal(visibility[5:8, 15], [0.2] * 3)
        self.assertEqual(np.argwhere(result.interpolated).tolist(), [[5, 15], [6, 15], [7, 15]])
        self.assertEqual(result.segments, [(0, 20)])

    def test_one_missing_joint_and_nonfinite_coordinates_are_repaired(self):
        expected, visibility = fixture()
        raw = expected.copy()
        raw[5, 15] = np.nan
        raw[6, 16] = np.inf
        result = repair_visibility_gaps(raw, visibility)
        np.testing.assert_allclose(result.coordinates, expected)
        self.assertEqual(result.interpolated.sum(), 2)

    def test_long_gap_splits_segments_without_using_uncertain_coordinates(self):
        raw, visibility = fixture()
        visibility[7:11, 15] = 0.1
        result = repair_visibility_gaps(raw, visibility)
        self.assertEqual(result.segments, [(0, 7), (11, 20)])
        self.assertTrue(np.isnan(result.coordinates[7:11, 15]).all())
        self.assertTrue((result.segment_ids[7:11] == -1).all())
        self.assertFalse(result.interpolated.any())

    def test_sequence_edges_and_never_seen_joint_are_not_extrapolated(self):
        raw, visibility = fixture()
        visibility[:2, 15] = 0.1
        visibility[-2:, 16] = 0.1
        result = repair_visibility_gaps(raw, visibility)
        self.assertEqual(result.segments, [(2, 18)])
        self.assertFalse(result.interpolated.any())
        visibility[:, 19] = 0.0
        self.assertEqual(repair_visibility_gaps(raw, visibility).segments, [])

    def test_threshold_equality_and_disabled_interpolation(self):
        raw, visibility = fixture()
        visibility[5, 15] = 0.5
        self.assertEqual(repair_visibility_gaps(raw, visibility).segments, [(0, 20)])
        visibility[5, 15] = 0.49
        result = repair_visibility_gaps(raw, visibility, max_gap_frames=0)
        self.assertEqual(result.segments, [(0, 5), (6, 20)])

    def test_invalid_options_and_empty_sequence(self):
        raw, visibility = fixture()
        for options in ({"max_gap_frames": -1}, {"max_gap_frames": 1.5}, {"visibility_threshold": np.nan}):
            with self.assertRaises(ValueError):
                repair_visibility_gaps(raw, visibility, **options)
        empty = repair_visibility_gaps(raw[:0], visibility[:0])
        self.assertEqual(empty.segments, [])


class TimelineAndExportTests(unittest.TestCase):
    def test_loader_reconstructs_missing_frames_and_preserves_partial_landmarks(self):
        raw, visibility = fixture(10)
        rows = rows_for(raw, visibility, skip_frames=(0, 4, 5, 9))
        rows = rows[~((rows[:, 0] == 7) & (rows[:, 1] == 15))][::-1]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.npz"
            np.savez(path, data=rows, fps=30.0, frame_count=10)
            timeline = load_pose_timeline(path)
        np.testing.assert_array_equal(timeline.frames, np.arange(10))
        self.assertTrue(np.isnan(timeline.coordinates[[0, 4, 5, 9]]).all())
        self.assertFalse(timeline.present[7, 15])
        self.assertEqual(timeline.visibility[7, 16], 0.9)
        self.assertEqual(timeline.fps, 30)
        self.assertTrue(timeline.duration_known)

    def test_loader_legacy_duration_and_duplicate_validation(self):
        raw, visibility = fixture(5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.npz"
            rows = rows_for(raw, visibility, skip_frames=(0, 4))
            np.savez(path, data=rows)
            timeline = load_pose_timeline(path)
            self.assertEqual(len(timeline.frames), 4)
            self.assertFalse(timeline.duration_known)
            self.assertIsNone(timeline.fps)
            np.savez(path, data=np.r_[rows, rows[:1]])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_pose_timeline(path)

    def test_missing_frames_low_visibility_and_hands_export_on_same_local_timeline(self):
        raw, visibility = fixture(25)
        visibility[10:14, 15] = 0.1  # long unreliable gap: two clips
        visibility[19, 16] = 0.2  # short uncertain wrist: repaired
        raw[19, 16, 0] = 10
        hand_rows = np.array([
            [t, 1, j, *(raw[t, 16] + [0.01 * j, 0, 0]), 0.97]
            for t in range(25) if t not in (5, 6) for j in range(21)
        ])
        with tempfile.TemporaryDirectory() as folder:
            path, output = Path(folder) / "fixture.npz", Path(folder) / "output"
            np.savez(path, data=rows_for(raw, visibility, skip_frames=(5, 6)),
                     hand_data=hand_rows, fps=30, frame_count=25)
            manifest = process_file(path, output, policy="strict")
            self.assertEqual(manifest["retained_frames"], 21)
            self.assertEqual(manifest["interpolated_samples"], 67)
            self.assertEqual([(s["source_start_frame"], s["source_end_frame"]) for s in manifest["segments"]], [(0, 9), (14, 24)])
            with np.load(output / "fixture" / "quality.npz") as quality:
                np.testing.assert_array_equal(quality["frame_numbers"], np.arange(25))
                self.assertTrue(quality["interpolated"][5:7].all())
                self.assertTrue(quality["unresolved"][10:14, 15].all())
                self.assertTrue(np.isnan(quality["cleaned"][10:14]).all())
            for clip in manifest["segments"]:
                body = pd.read_csv(output / "fixture" / clip["files"][0])
                hands = pd.read_csv(output / "fixture" / clip["files"][1])
                self.assertEqual(len(body), clip["frames"] * 33)
                np.testing.assert_array_equal(body["frame"].unique(), np.arange(clip["frames"]))
                self.assertTrue(np.isfinite(body.to_numpy()).all())
                body_wrist = body[body.landmark == 16].set_index("frame")
                hand_wrist = hands[hands.landmark == 0].set_index("frame")
                np.testing.assert_allclose(hand_wrist[["x", "y", "z"]], body_wrist.loc[hand_wrist.index, ["x", "y", "z"]])
            first = pd.read_csv(output / "fixture" / manifest["segments"][0]["files"][0])
            self.assertTrue((first[first.frame.isin([5, 6])].visibility == 0).all())
            second = pd.read_csv(output / "fixture" / manifest["segments"][1]["files"][0])
            self.assertEqual(second[(second.frame == 5) & (second.landmark == 16)].visibility.item(), 0.2)
            # Rerunning with another threshold removes only obsolete generated clips.
            unrelated = output / "fixture" / "keep.txt"
            unrelated.write_text("keep")
            updated = process_file(path, output, visibility_threshold=0.05)
            self.assertEqual(len(updated["segments"]), 1)
            self.assertFalse((output / "fixture" / manifest["segments"][1]["files"][0]).exists())
            self.assertTrue(unrelated.exists())

    def test_no_detection_produces_explicit_empty_manifest_without_invalid_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path, output = Path(folder) / "empty.npz", Path(folder) / "output"
            np.savez(path, data=np.empty((0, 6)), fps=30.0, frame_count=10)
            manifest = process_file(path, output, policy="strict")
            self.assertEqual(manifest["total_frames"], 10)
            self.assertEqual(manifest["excluded_frames"], 10)
            self.assertEqual(manifest["segments"], [])
            self.assertEqual(list((output / "empty").glob("*.csv")), [])
            saved = json.loads((output / "empty" / "manifest.json").read_text())
            self.assertEqual(saved["segments"], [])


if __name__ == "__main__":
    unittest.main()
