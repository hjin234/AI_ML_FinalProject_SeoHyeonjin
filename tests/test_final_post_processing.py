"""Run all processing stages and verify the final Unity bundle contract."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.p1_6_post_processing_final import run_pipeline, validate_unity_clip


def write_raw(path, *, split=False):
    n = 30
    raw = np.zeros((n, 33, 3))
    raw[:, :, 1] = .3
    raw[:, [29, 30, 31, 32], 1] = -.8
    raw[:, [31, 32], 2] = .1
    raw[8, 15, 0] = .5
    visibility = np.full((n, 33), .9)
    visibility[5, 13] = .2
    visibility[18:25, 30] = .1
    if split:
        visibility[12:16, 11] = .1
    rows = [[t, j, *raw[t, j], visibility[t, j]] for t in range(n) for j in range(33)]
    hands = [[t, 0, j, *(raw[t, 15] + [.001 * j, 0, 0]), .95]
             for t in range(n) for j in range(21)]
    np.savez(path, data=rows, hand_data=hands, fps=30, frame_count=n)


class FinalPipelineTests(unittest.TestCase):
    def test_all_stages_feed_paired_unity_csv_and_source_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            source = raw_dir / "fixture.npz"
            write_raw(source)
            original = source.read_bytes()
            result = run_pipeline(raw_dir, root / "work", root / "final")
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(result["total_frames"], 30)
            self.assertEqual(len(result["clips"]), 1)
            clip = result["clips"][0]
            self.assertEqual(clip["files"]["body_csv"], "fixture_final_target.csv")
            self.assertEqual(clip["files"]["hands_csv"], "fixture_final_hands_target.csv")
            self.assertEqual(clip["fps"], 30)
            for key, name in clip["files"].items():
                self.assertEqual(hashlib.sha256((root / "final" / name).read_bytes()).hexdigest(), clip["sha256"][key])
            with np.load(root / "final" / clip["files"]["quality_npz"]) as q:
                self.assertTrue(q["interpolated"][5, 13])
                self.assertTrue(q["outliers"][8, 15])
                self.assertTrue(q["fallback"][18:25, 30].all())
                self.assertFalse(q["smoothing_windows"][18:25, 30].any())
                self.assertTrue(q["contacts"][2:].any())
                np.testing.assert_allclose(q["coordinates"][:, 15, 0], 0, atol=1e-12)
                expected = q["coordinates"].copy()
                expected[:, :, 1] += q["root_height"][:, None]
                np.testing.assert_array_equal(q["target"], expected)
            body = pd.read_csv(root / "final" / clip["files"]["body_csv"])
            self.assertEqual(body[(body.frame == 5) & (body.landmark == 13)].visibility.item(), .2)
            self.assertEqual(json.loads((root / "final" / "manifest.json").read_text())["total_frames"], 30)
            self.assertTrue((root / "final" / "UNITY_IMPORT.txt").is_file())

    def test_core_gap_exports_separate_clips_and_no_compressed_join(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            write_raw(raw_dir / "fixture.npz", split=True)
            result = run_pipeline(raw_dir, root / "work", root / "final")
            self.assertEqual(result["total_frames"], 26)
            self.assertEqual([(c["source_start_frame"], c["source_end_frame"]) for c in result["clips"]], [(0, 11), (16, 29)])
            for i, clip in enumerate(result["clips"]):
                self.assertEqual(clip["files"]["body_csv"], f"fixture_seg{i:03d}_final_target.csv")
                validate_unity_clip(*(root / "final" / clip["files"][k] for k in ("body_csv", "hands_csv", "quality_npz")))

    def test_empty_input_is_rejected_without_creating_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "No raw keypoints"):
                run_pipeline(root / "raw", root / "work", root / "final")
            self.assertFalse((root / "final").exists())


if __name__ == "__main__":
    unittest.main()
