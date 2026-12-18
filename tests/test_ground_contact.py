"""Contact persistence, uncertainty, airborne roots and rigid body/hand export."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.p1_5_ground_contact import process_video
from utils.ground_contact import correct_ground_contact


def fixture(n=25):
    xyz = np.zeros((n, 33, 3))
    xyz[:, :, 1] = .3
    xyz[:, [29, 30, 31, 32], 1] = -.8
    xyz[:, [29, 31], 0] = -.15
    xyz[:, [30, 32], 0] = .15
    xyz[:, [31, 32], 2] = .1
    return xyz, np.ones((n, 33), dtype=bool), np.full((n, 33), .9)


class GroundContactTests(unittest.TestCase):
    def test_standing_requires_persistence_then_places_soles_at_zero(self):
        xyz, usable, visibility = fixture()
        result = correct_ground_contact(xyz, usable, visibility)
        self.assertFalse(result.contacts[:2].any())
        self.assertTrue(result.contacts[2:].all())
        np.testing.assert_allclose(result.root_height, .8)
        np.testing.assert_allclose(result.target[:, [29, 30, 31, 32], 1], 0)
        self.assertFalse(result.height_valid[:2].any())
        self.assertTrue(result.height_valid[2:].all())

    def test_raised_swing_foot_is_not_pulled_to_the_floor(self):
        xyz, usable, visibility = fixture()
        xyz[8:, [29, 31], 1] += .2
        result = correct_ground_contact(xyz, usable, visibility)
        self.assertFalse(result.contacts[10:, 0].any())
        self.assertTrue(result.contacts[10:, 1].all())
        np.testing.assert_allclose(result.target[10:, 31, 1], .2)
        np.testing.assert_allclose(result.root_height, .8)

    def test_toe_support_does_not_flatten_a_raised_heel(self):
        xyz, usable, visibility = fixture()
        xyz[8:, 29, 1] += .15
        result = correct_ground_contact(xyz, usable, visibility)
        self.assertTrue(result.contacts[8:, 0].all())
        np.testing.assert_array_equal(result.sole_landmarks[8:, 0], 31)
        np.testing.assert_allclose(result.target[8:, 29, 1], .15)

    def test_low_confidence_outlier_is_not_a_floor_anchor(self):
        xyz, usable, visibility = fixture()
        xyz[8:13, 29, 1] = -3
        visibility[8:13, 29] = .1
        result = correct_ground_contact(xyz, usable, visibility)
        np.testing.assert_allclose(result.root_height, .8)
        self.assertFalse((result.sole_landmarks[8:13, 0] == 29).any())

    def test_higher_foot_does_not_lower_body_when_lower_foot_is_unstable(self):
        xyz, usable, visibility = fixture()
        xyz[8:, [29, 31], 1] -= .05
        xyz[8:, [30, 32], 1] += .02
        result = correct_ground_contact(xyz, usable, visibility)
        self.assertFalse(result.height_valid[8])
        self.assertAlmostEqual(result.root_height[8], .8)

    def test_lost_support_holds_height_and_marks_uncertainty(self):
        xyz, usable, visibility = fixture()
        usable[8:16, [29, 30, 31, 32]] = False
        result = correct_ground_contact(xyz, usable, visibility)
        self.assertFalse(result.contacts[8:16].any())
        self.assertFalse(result.height_valid[8:16].any())
        np.testing.assert_allclose(result.root_height[8:16], .8)
        np.testing.assert_array_equal(result.height_source[8:16], 2)

    def test_fast_simultaneous_local_rise_is_not_reacquired_as_floor(self):
        xyz, usable, visibility = fixture()
        xyz[8:18, [29, 30, 31, 32], 1] += .2
        result = correct_ground_contact(xyz, usable, visibility)
        self.assertFalse(result.contacts[8:18].any())
        self.assertFalse(result.height_valid[8:18].any())
        np.testing.assert_allclose(result.root_height[8:18], .8)
        np.testing.assert_allclose(result.target[8:18, 31, 1], .2)
        # Pelvis-relative data cannot certify this as flight.
        self.assertFalse(result.airborne.any())

    def test_absolute_root_preserves_true_airborne_height(self):
        xyz, usable, visibility = fixture()
        root = np.full(25, .8)
        root[8:18] = 1.05
        result = correct_ground_contact(xyz, usable, visibility, absolute_root_height=root)
        np.testing.assert_array_equal(result.root_height, root)
        self.assertTrue(result.airborne[8:18].all())
        self.assertFalse(result.contacts[8:18].any())
        np.testing.assert_allclose(result.target[8:18, 31, 1], .25)

    def test_gap_resets_state_and_height_does_not_bridge_source_frames(self):
        xyz, usable, visibility = fixture(16)
        xyz[8:, [29, 30, 31, 32], 1] = -.5
        frames = np.r_[np.arange(8), np.arange(8, 16) + 10]
        result = correct_ground_contact(xyz, usable, visibility, frames)
        self.assertFalse(result.contacts[8:10].any())
        np.testing.assert_allclose(result.root_height[8:], .5)

    def test_one_translation_preserves_all_bones_without_coordinate_clipping(self):
        xyz, usable, visibility = fixture()
        xyz[:, 15, 1] = -1.0  # retain a bad/low hand measurement for audit
        original = xyz.copy()
        result = correct_ground_contact(xyz, usable, visibility)
        np.testing.assert_array_equal(xyz, original)
        np.testing.assert_allclose(result.target - result.target[:, :1], xyz - xyz[:, :1], atol=1e-12)
        self.assertTrue((result.target[:, 15, 1] < 0).all())

    def test_no_reliable_foot_never_creates_confident_ground(self):
        xyz, usable, visibility = fixture()
        usable[:, [29, 30, 31, 32]] = False
        result = correct_ground_contact(xyz, usable, visibility)
        self.assertFalse(result.height_valid.any())
        np.testing.assert_array_equal(result.root_height, 0)
        np.testing.assert_array_equal(result.target, xyz)

    def test_invalid_parameters_and_empty_input(self):
        xyz, usable, visibility = fixture(0)
        result = correct_ground_contact(xyz, usable, visibility)
        self.assertEqual(result.target.shape, (0, 33, 3))
        for options in ({"enter_frames": 0}, {"height_alpha": 2}, {"exit_step": .001}):
            with self.assertRaises(ValueError):
                correct_ground_contact(xyz, usable, visibility, **options)


class GroundExportTests(unittest.TestCase):
    def test_exports_keep_scores_masks_and_hand_offsets_and_previous_stage(self):
        xyz, usable, visibility = fixture(12)
        xyz[:, 15, 1] = -.75
        hand_data = [[t, 0, j, *(xyz[t, 15] + [0, -.01 * j, 0]), .95]
                     for t in range(12) for j in range(21)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "raw.npz"
            np.savez(source, hand_data=hand_data)
            input_dir = root / "smoothing" / "fixture"
            input_dir.mkdir(parents=True)
            data_name = "fixture_seg000_data.npz"
            np.savez(input_dir / data_name, coordinates=xyz, target=xyz + [0, .8, 0],
                     frame_numbers=np.arange(12), usable=usable, visibility=visibility,
                     training_valid=np.ones(12, bool), interpolated=np.zeros((12, 33), bool))
            upstream = {"video": "fixture", "source": str(source), "fps": 30,
                        "training_valid_frames": 12, "training_segments": [],
                        "segments": [{"segment_id": 0, "files": [data_name]}]}
            manifest = input_dir / "manifest.json"
            manifest.write_text(json.dumps(upstream))
            original_manifest = manifest.read_bytes()
            result = process_video(manifest, root / "ground")
            self.assertEqual(result["retained_frames"], 12)
            self.assertEqual(result["height_uncertain_frames"], 2)
            self.assertEqual(result["ground_training_valid_frames"], 10)
            self.assertFalse(result["horizontal_foot_lock"])
            self.assertEqual(manifest.read_bytes(), original_manifest)
            clip = result["segments"][0]
            destination = root / "ground" / "fixture"
            body = pd.read_csv(destination / clip["files"][0])
            hands = pd.read_csv(destination / clip["files"][1])
            with np.load(destination / clip["files"][2]) as saved:
                np.testing.assert_array_equal(saved["coordinates"], xyz)
                np.testing.assert_array_equal(saved["visibility"], visibility)
                self.assertFalse(saved["ground_training_valid"][:2].any())
                np.testing.assert_allclose(body[["x", "y", "z"]], saved["target"].reshape(-1, 3))
                wrist = hands[hands.landmark == 0]
                tip = hands[hands.landmark == 20]
                np.testing.assert_allclose(wrist[["x", "y", "z"]], saved["target"][:, 15])
                np.testing.assert_allclose(tip[["x", "y", "z"]], saved["target"][:, 15] + [0, -.2, 0])
                self.assertTrue((tip.y < 0).all())
            np.testing.assert_allclose(body.visibility, .9)
            with self.assertRaisesRegex(ValueError, "separate"):
                process_video(manifest, root / "smoothing")


if __name__ == "__main__":
    unittest.main()
