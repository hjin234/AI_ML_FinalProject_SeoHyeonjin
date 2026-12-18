"""Short-spike behavior and the body/hand export path; no preview server needed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import p1_2_post_processing as post
from utils.temporal_outliers import remove_temporal_outliers


class TemporalOutlierTests(unittest.TestCase):
    def motion(self, n_frames=25):
        motion = np.zeros((n_frames, 33, 3))
        motion[:, :, 0] = np.arange(n_frames)[:, None] * 0.002
        return motion

    def test_isolated_spike_is_interpolated_without_changing_other_joints(self):
        expected = self.motion()
        raw = expected.copy()
        raw[12, 15] += [0.5, -0.4, 0.3]
        original = raw.copy()
        cleaned, mask = remove_temporal_outliers(raw)
        np.testing.assert_allclose(cleaned, expected)
        np.testing.assert_array_equal(raw, original)
        self.assertEqual(np.argwhere(mask).tolist(), [[12, 15]])

    def test_two_frame_spike_is_interpolated_together(self):
        expected = self.motion()
        raw = expected.copy()
        raw[11:13, 27] += [0.0, -0.8, 0.0]
        cleaned, mask = remove_temporal_outliers(raw)
        np.testing.assert_allclose(cleaned, expected)
        self.assertEqual(np.argwhere(mask).tolist(), [[11, 27], [12, 27]])

    def test_fast_continuous_motion_and_multiframe_punch_are_preserved(self):
        raw = self.motion(51)
        # Fast linear travel, followed by a smooth, fast out-and-back punch.
        raw[:, 15, 0] = np.arange(51) * 0.3
        raw[:, 16, 0] = 0.8 * np.exp(-0.5 * ((np.arange(51) - 25) / 2.5) ** 2)
        cleaned, mask = remove_temporal_outliers(raw)
        np.testing.assert_array_equal(cleaned, raw)
        self.assertFalse(mask.any())

    def test_sustained_position_change_is_preserved(self):
        raw = self.motion()
        raw[12:, 15, 1] += 0.8
        cleaned, mask = remove_temporal_outliers(raw)
        np.testing.assert_array_equal(cleaned, raw)
        self.assertFalse(mask.any())

    def test_long_corrupt_interval_is_left_for_separate_handling(self):
        raw = self.motion()
        raw[10:14, 15, 1] += 0.8
        cleaned, mask = remove_temporal_outliers(raw)
        np.testing.assert_array_equal(cleaned, raw)
        self.assertFalse(mask.any())

    def test_does_not_bridge_missing_source_frames(self):
        raw = self.motion()
        raw[12, 15, 1] = 0.8
        frames = np.arange(len(raw))
        frames[13:] += 5
        cleaned, mask = remove_temporal_outliers(raw, frames)
        np.testing.assert_array_equal(cleaned, raw)
        self.assertFalse(mask.any())

    def test_small_jitter_and_sequence_endpoints_are_preserved(self):
        raw = self.motion()
        raw[12, 15, 1] = 0.05
        raw[[0, -1], 15, 1] = 0.8
        cleaned, mask = remove_temporal_outliers(raw)
        np.testing.assert_array_equal(cleaned, raw)
        self.assertFalse(mask.any())

    def test_dynamic_threshold_preserves_spike_like_motion_in_fast_region(self):
        raw = self.motion()
        raw[:, 15, 1] = np.arange(len(raw)) % 2 * 0.2
        cleaned, mask = remove_temporal_outliers(raw)
        np.testing.assert_array_equal(cleaned, raw)
        self.assertFalse(mask.any())

    def test_empty_and_short_sequences_are_safe(self):
        for length in (0, 1, 2):
            raw = self.motion(length)
            cleaned, mask = remove_temporal_outliers(raw)
            np.testing.assert_array_equal(cleaned, raw)
            self.assertEqual(mask.shape, (length, 33))

    def test_invalid_data_is_rejected_explicitly(self):
        raw = self.motion()
        raw[2, 3, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            remove_temporal_outliers(raw)
        for frames in (np.zeros(25), np.arange(24), np.arange(25) + 0.5):
            with self.assertRaisesRegex(ValueError, "frame_numbers"):
                remove_temporal_outliers(self.motion(), frames)


class PostProcessingIntegrationTests(unittest.TestCase):
    def test_saved_target_and_hands_use_corrected_pose(self):
        n_frames = 25
        raw = np.zeros((n_frames, 33, 3))
        raw[:, :, 1] = 0.8
        raw[:, [31, 32], 1] = 0.0
        raw[12, 15, 0] = 0.8  # wrist spike, copied into the extracted hand
        raw[16, 31, 1] = -0.8  # foot spike must not shift the entire body
        frames = np.arange(n_frames) + 100
        body_rows = [
            [frames[t], joint, *raw[t, joint], 0.9]
            for t in range(n_frames) for joint in range(33)
        ]
        hand_rows = [
            [frames[t], 0, joint, *(raw[t, 15] + [0.01 * joint, 0, 0]), 0.95]
            for t in range(n_frames) for joint in range(21)
        ]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            input_dir, output_dir = root / "raw", root / "processed"
            input_dir.mkdir()
            np.savez(input_dir / "fixture.npz", data=body_rows, hand_data=hand_rows)
            with patch.object(post, "RAW_KEYPOINTS_DIR", str(input_dir)), \
                    patch.object(post, "OUT_DIR", str(output_dir)):
                output_dir.mkdir()
                post.main(preview=False)

            np.testing.assert_array_equal(np.load(output_dir / "fixture_raw.npy"), raw)
            cleaned = np.load(output_dir / "fixture_cleaned.npy")
            target = np.load(output_dir / "fixture_target.npy")
            np.testing.assert_array_equal(target, cleaned)
            self.assertEqual(cleaned[12, 15, 0], 0)
            self.assertEqual(cleaned[16, 0, 1], 0.8)
            with np.load(output_dir / "fixture_outliers.npz") as report:
                np.testing.assert_array_equal(report["frame_numbers"], frames)
                self.assertEqual(np.argwhere(report["mask"]).tolist(), [[12, 15], [16, 31]])

            body = pd.read_csv(output_dir / "fixture_target.csv")
            hands = pd.read_csv(output_dir / "fixture_hands_target.csv")
            self.assertEqual(body.shape, (n_frames * 33, 6))
            self.assertEqual(hands.shape, (n_frames * 21, 7))
            wrist = hands[hands["landmark"] == 0]
            np.testing.assert_allclose(wrist[["x", "y", "z"]], target[:, 15])
            fingers = hands[(hands["frame"] == 12) & (hands["landmark"] == 20)]
            np.testing.assert_allclose(fingers[["x", "y", "z"]], [[0.2, 0.8, 0]])
            np.testing.assert_allclose(hands["handedness_score"], 0.95)


if __name__ == "__main__":
    unittest.main()
