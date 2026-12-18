"""Time-axis smoothing, short/gapped clips and exported body/hand consistency."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.p1_3_visibility_processing import process_file
from scripts.p1_4_smoothing import process_video
from utils.temporal_smoothing import smooth_pose_sequence


class SmoothingTests(unittest.TestCase):
    def test_linear_and_quadratic_motion_are_preserved_including_boundaries(self):
        t = np.linspace(-1, 1, 31)
        raw = np.zeros((len(t), 33, 3))
        raw[:, :, 0] = t[:, None]
        raw[:, :, 1] = (t ** 2)[:, None]
        raw[:, :, 2] = 0.25
        original = raw.copy()
        smoothed, effective = smooth_pose_sequence(raw)
        self.assertEqual(effective, 5)
        np.testing.assert_allclose(smoothed, raw, atol=1e-12)
        np.testing.assert_array_equal(raw, original)

    def test_reduces_known_noise_against_synthetic_ground_truth(self):
        t = np.linspace(0, 1, 101)
        truth = np.broadcast_to(t[:, None, None], (101, 33, 3)).copy()
        noise = np.random.default_rng(42).normal(0, 0.02, truth.shape)
        noisy = truth + noise
        smoothed, _ = smooth_pose_sequence(noisy)
        self.assertLess(np.mean((smoothed - truth) ** 2), 0.65 * np.mean(noise ** 2))

    def test_short_clips_are_copied_without_padding_or_invented_frames(self):
        for length in range(5):
            raw = np.random.default_rng(length).normal(size=(length, 33, 3))
            smoothed, effective = smooth_pose_sequence(raw)
            self.assertEqual(effective, 0)
            np.testing.assert_array_equal(smoothed, raw)
            self.assertFalse(np.shares_memory(smoothed, raw))

    def test_requested_window_is_reduced_to_a_valid_odd_size(self):
        raw = np.random.default_rng(42).normal(size=(6, 33, 3))
        smoothed, effective = smooth_pose_sequence(raw, window_length=9)
        self.assertEqual(effective, 5)
        self.assertEqual(smoothed.shape, raw.shape)

    def test_no_mixing_between_joints_and_coordinate_axes(self):
        raw = np.zeros((15, 33, 3))
        raw[7, 15, 0] = 1
        smoothed, _ = smooth_pose_sequence(raw)
        self.assertLess(smoothed[7, 15, 0], 1)
        np.testing.assert_array_equal(smoothed[:, :15], raw[:, :15])
        np.testing.assert_array_equal(smoothed[:, 16:], raw[:, 16:])
        np.testing.assert_array_equal(smoothed[:, :, 1:], raw[:, :, 1:])

    def test_missing_frames_and_nonfinite_values_are_rejected(self):
        raw = np.zeros((10, 33, 3))
        frames = np.r_[np.arange(5), np.arange(5, 10) + 4]
        with self.assertRaisesRegex(ValueError, "consecutive"):
            smooth_pose_sequence(raw, frames)
        raw[4, 15, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            smooth_pose_sequence(raw)

    def test_invalid_filter_options_are_rejected(self):
        raw = np.zeros((10, 33, 3))
        for options in ({"window_length": 4}, {"window_length": 1},
                        {"polyorder": -1}, {"polyorder": 4}, {"polyorder": 1.5}):
            with self.assertRaises(ValueError):
                smooth_pose_sequence(raw, **options)


class SmoothingExportTests(unittest.TestCase):
    def test_segments_stay_separate_and_hands_follow_smoothed_wrists(self):
        n = 25
        raw = np.zeros((n, 33, 3))
        raw[:, :, 1] = 0.8
        raw[:, [31, 32], 1] = 0
        raw[14:, :, 0] = 10  # must never blend with the first clip across a gap
        raw[:, 15, 0] += 0.02 * (-1.0) ** np.arange(n)
        visibility = np.full((n, 33), 0.9)
        visibility[10:14, 13] = 0.1
        visibility[5, 14] = 0.2
        rows = [[t, j, *raw[t, j], visibility[t, j]] for t in range(n) for j in range(33)]
        hands = [[t, 0, j, *(raw[t, 15] + [0.001 * j, 0, 0]), 0.97]
                 for t in range(n) for j in range(21)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "fixture.npz"
            np.savez(source, data=rows, hand_data=hands, fps=30.0, frame_count=n)
            upstream = process_file(source, root / "visibility", policy="strict")
            upstream_manifest = root / "visibility" / "fixture" / "manifest.json"
            untouched = upstream_manifest.read_bytes()
            result = process_video(upstream_manifest, root / "smoothing")
            self.assertEqual(result["retained_frames"], 21)
            self.assertEqual(result["applied_segments"], 2)
            self.assertEqual(result["fps"], 30)
            self.assertEqual(upstream_manifest.read_bytes(), untouched)
            for upstream_clip, clip in zip(upstream["segments"], result["segments"]):
                out = root / "smoothing" / "fixture"
                with np.load(out / clip["files"][2]) as data, np.load(root / "visibility" / "fixture" / upstream_clip["files"][2]) as previous:
                    np.testing.assert_array_equal(data["before"], previous["coordinates"])
                    for key in ("visibility", "frame_numbers", "interpolated", "outliers"):
                        np.testing.assert_array_equal(data[key], previous[key])
                    expected_x = 0 if clip["segment_id"] == 0 else 10
                    np.testing.assert_allclose(data["coordinates"][:, 0, 0], expected_x, atol=1e-12)
                    self.assertLess(np.std(data["coordinates"][:, 15, 0]), np.std(data["before"][:, 15, 0]))
                    body = pd.read_csv(out / clip["files"][0])
                    hands_csv = pd.read_csv(out / clip["files"][1])
                    np.testing.assert_allclose(body[["x", "y", "z"]], data["target"].reshape(-1, 3), atol=1e-12)
                    np.testing.assert_allclose(body.visibility.to_numpy().reshape(-1, 33), data["visibility"])
                    hand_wrist = hands_csv[hands_csv.landmark == 0]
                    np.testing.assert_allclose(hand_wrist[["x", "y", "z"]], data["target"][:, 15], atol=1e-12)
                    fingertips = hands_csv[hands_csv.landmark == 20]
                    np.testing.assert_allclose(fingertips[["x", "y", "z"]], data["target"][:, 15] + [0.02, 0, 0], atol=1e-12)

    def test_empty_video_and_same_directory_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "empty.npz"
            np.savez(source, data=np.empty((0, 6)), fps=30.0, frame_count=10)
            process_file(source, root / "visibility", policy="strict")
            manifest = root / "visibility" / "empty" / "manifest.json"
            result = process_video(manifest, root / "smoothing")
            self.assertEqual(result["segments"], [])
            self.assertEqual(result["retained_frames"], 0)
            with self.assertRaisesRegex(ValueError, "separate"):
                process_video(manifest, root / "visibility")


if __name__ == "__main__":
    unittest.main()
