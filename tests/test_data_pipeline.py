import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from taekwondo.data import build_dataset, interval_label, make_windows, read_annotations, read_manifest
from taekwondo.preprocessing import load_motion, process_file, repair_positions, resample_motion, resolve_config


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def motion(self, name="motion.npz", n=120, fps=30, gap=None, cut=None, offset=0):
        time = offset + np.arange(n) / fps
        p = np.zeros((n, 33, 3), np.float32)
        p[:, :, 0] = np.arange(33)[None, :] / 100
        p[:, 11:13, 1] = 0.5
        p[:, 15, 0] = np.sin(time)
        visibility = np.ones((n, 33), np.float32)
        if gap:
            p[slice(*gap)] = np.nan
            visibility[slice(*gap)] = 0
        cuts = np.zeros(n, bool)
        cuts[0] = True
        if cut:
            cuts[cut] = True
        path = self.root / name
        np.savez_compressed(path, positions=p, timestamps=time, visibility=visibility, cuts=cuts, fps=fps)
        return path

    def csv(self, name, fields, rows):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        return path

    def test_timing_quality_and_no_time_compression(self):
        path = self.motion(gap=(40, 60), offset=12)
        windows = make_windows(path, {})
        np.testing.assert_allclose(windows["start_sec"], 12 + np.arange(7) * .5)
        self.assertFalse(windows["valid"][2])
        self.assertTrue(windows["valid"][0])
        self.assertTrue(np.isfinite(windows["X"]).all())
        self.assertEqual(windows["X"].shape, (7, 30, 99))

    def test_cut_and_short_gap(self):
        path = self.motion(gap=(20, 22), cut=60)
        windows = make_windows(path, {})
        self.assertTrue(windows["valid"][0])
        self.assertFalse(windows["valid"][3])
        self.assertTrue(windows["valid"][4])
        raw = load_motion(path)
        raw["cuts"][21] = True
        repaired, _ = repair_positions(raw["positions"], raw["timestamps"], raw["visibility"], raw["cuts"], {})
        self.assertTrue(np.isnan(repaired[20, 15]).all())

    def test_partial_core_quality_requires_anchors_and_preserves_default(self):
        path = self.motion(n=90)
        raw = load_motion(path)
        raw["positions"][:, [13, 15]] = np.nan
        raw["visibility"][:, [13, 15]] = 0
        np.savez_compressed(path, **raw)
        default = make_windows(path, {})
        sampled = resample_motion(raw, {})["positions"]
        old_frame_valid = np.isfinite(sampled[:, resolve_config()["required_joints"]]).all(axis=(1, 2))
        old_quality = np.asarray([old_frame_valid[start:start + 30].mean() for start in range(0, 61, 15)])
        np.testing.assert_array_equal(default["quality"], old_quality)
        self.assertFalse(default["valid"].any())
        relaxed = {"min_core_joint_fraction": 10 / 12}
        accepted = make_windows(path, relaxed)
        self.assertTrue(accepted["valid"].all())
        np.testing.assert_array_equal(accepted["quality"], np.ones(5))
        np.testing.assert_array_equal(accepted["X"], default["X"])
        self.assertTrue(np.isfinite(accepted["X"]).all())
        anchors_missing = {key: value.copy() for key, value in raw.items()}
        anchors_missing["positions"][:, 13] = 0
        anchors_missing["visibility"][:, 13] = 1
        anchors_missing["positions"][:, 11] = np.nan
        anchors_missing["visibility"][:, 11] = 0
        anchor_path = self.root / "anchor_missing.npz"
        np.savez_compressed(anchor_path, **anchors_missing)
        self.assertFalse(make_windows(anchor_path, relaxed)["valid"].any())
        gap_path = self.motion("full_gap.npz", gap=(40, 60))
        self.assertFalse(make_windows(gap_path, relaxed)["valid"][2])
        cut_path = self.motion("cut.npz", cut=60)
        self.assertFalse(make_windows(cut_path, relaxed)["valid"][3])
        with self.assertRaisesRegex(ValueError, "min_core_joint_fraction"):
            resolve_config({"min_core_joint_fraction": 1.1})
        with self.assertRaisesRegex(ValueError, "anchor_joints"):
            resolve_config({"anchor_joints": [33]})

    def test_resampling_scale_velocity(self):
        a = self.motion(n=60, fps=15)
        windows = make_windows(a, {"feature_mode": "normalized_velocity"})
        self.assertEqual(windows["X"].shape[-1], 198)
        self.assertTrue(windows["valid"].all())
        self.assertTrue(np.isfinite(windows["X"]).all())
        raw = load_motion(a)
        raw["positions"] = raw["positions"] * 3 + np.array([5, 2, 0])
        b = self.root / "scaled.npz"
        np.savez_compressed(b, **raw)
        np.testing.assert_allclose(windows["X"], make_windows(b, {"feature_mode": "normalized_velocity"})["X"], atol=4e-5)

    def test_annotations_do_not_invent_background(self):
        intervals = [{"start_sec": 0, "end_sec": 2, "label": "kick"}]
        self.assertEqual(interval_label(.5, 1.5, intervals, .8)[0], 1)
        self.assertIsNone(interval_label(2, 3, intervals, .8)[0])
        self.assertIsNone(interval_label(1.4, 2.4, intervals, .8)[0])

    def test_annotations_validate_uncertainty_before_filtering(self):
        from taekwondo.evaluation import confirmed_regions, read_annotations as read_evaluation_annotations
        fields = ["video_id", "start_sec", "end_sec", "label", "status"]
        confirmed = dict(zip(fields, ["v", 0, 10, "kick", "confirmed"]))
        uncertain = dict(zip(fields, ["v", 4, 5, "kick", "uncertain"]))
        path = self.csv("overlap.csv", fields, [confirmed, uncertain])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            read_annotations(path)
        with self.assertRaisesRegex(ValueError, "overlap"):
            confirmed_regions(read_evaluation_annotations(path), 10)
        path = self.csv("separate.csv", fields, [{**confirmed, "end_sec": 4}, uncertain,
                                                {**confirmed, "start_sec": 5}])
        accepted = read_annotations(path)["v"]
        self.assertEqual(len(accepted), 2)
        self.assertTrue(all(row["status"] == "confirmed" for row in accepted))
        self.assertIsNone(interval_label(4, 5, accepted, .8)[0])
        path = self.csv("bad_status.csv", fields, [{**uncertain, "status": "unreviewed"}])
        for reader in (read_annotations, read_evaluation_annotations):
            with self.assertRaisesRegex(ValueError, "status"):
                reader(path)
        path = self.csv("invalid_uncertain.csv", fields, [{**uncertain, "end_sec": 3}])
        with self.assertRaises(ValueError):
            read_annotations(path)
        path = self.csv("uncertain_overlap.csv", fields, [uncertain, {**uncertain, "start_sec": 4.5, "end_sec": 6}])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            read_annotations(path)

    def test_group_leakage_and_no_test_file_access(self):
        fields = ["video_id", "original_source_id", "performer_id", "split", "video_path", "keypoints_path"]
        train = self.motion("train.npz")
        val = self.motion("val.npz")
        rows = [dict(zip(fields, ["a", "source_a", "person_a", "train", "unused.mp4", str(train)])),
                dict(zip(fields, ["b", "source_b", "person_b", "val", "unused2.mp4", str(val)])),
                dict(zip(fields, ["c", "source_c", "person_c", "test", "unused3.mp4", "intentionally_missing_test.npz"]))]
        manifest = self.csv("manifest.csv", fields, rows)
        annotations = self.csv("annotations.csv", ["video_id", "start_sec", "end_sec", "label", "status"],
            [{"video_id": v, "start_sec": 0, "end_sec": 4, "label": "punch", "status": "confirmed"} for v in ["a", "b", "c"]])
        output, meta = build_dataset(manifest, annotations, self.root / "dataset", {})
        self.assertFalse(meta["test_included"])
        self.assertEqual(meta["counts"]["train"]["windows"], 7)
        with np.load(output, allow_pickle=False) as arrays:
            self.assertNotIn("X_test", arrays)
        rows[1]["performer_id"] = "person_a"
        manifest = self.csv("bad_manifest.csv", fields, rows)
        with self.assertRaisesRegex(ValueError, "leakage"):
            read_manifest(manifest)

    def test_extractor_preserves_missing_frames_and_original_start_time(self):
        import cv2
        from scripts.p1_create_raw_keypoints import extract_3d_keypoints
        video = self.root / "blank_fixture.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
        self.assertTrue(writer.isOpened())
        for _ in range(45):
            writer.write(np.zeros((120, 160, 3), np.uint8))
        writer.release()
        destination = self.root / "blank_fixture.npz"
        extract_3d_keypoints(video, destination, start_sec=.5, end_sec=1.0)
        data = load_motion(destination)
        self.assertEqual(len(data["positions"]), 15)
        self.assertTrue(np.isnan(data["positions"]).all())
        np.testing.assert_allclose(data["timestamps"], .5 + np.arange(15) / 30, atol=1e-6)
        self.assertEqual(data["frame_ids"][0], 15)

    def test_processed_round_trip(self):
        source = self.motion(gap=(20, 22))
        destination = self.root / "processed.npz"
        process_file(source, destination, {})
        raw, processed = load_motion(source), load_motion(destination)
        np.testing.assert_array_equal(raw["timestamps"], processed["timestamps"])
        self.assertTrue(np.isfinite(processed["positions"][20:22]).all())
        np.testing.assert_allclose(make_windows(source, {})["X"], make_windows(destination, {})["X"])

    def test_processed_raw_preservation_when_threshold_changes(self):
        source = self.motion(n=60)
        raw = load_motion(source)
        raw["visibility"][:, 15] = .4
        np.savez_compressed(source, **raw)
        first, second = self.root / "processed_first.npz", self.root / "processed_again.npz"
        process_file(source, first, {"min_visibility": .5})
        self.assertTrue(np.isnan(load_motion(first)["positions"][:, 15]).all())
        lower_threshold = {"min_visibility": .3}
        original_windows = make_windows(source, lower_threshold)
        processed_windows = make_windows(first, lower_threshold)
        self.assertTrue(original_windows["valid"].all())
        np.testing.assert_array_equal(original_windows["valid"], processed_windows["valid"])
        np.testing.assert_array_equal(original_windows["X"], processed_windows["X"])
        process_file(first, second, {"min_visibility": .8})
        twice = load_motion(second)
        np.testing.assert_array_equal(twice["raw_positions"], raw["positions"])
        np.testing.assert_array_equal(make_windows(second, lower_threshold)["X"], original_windows["X"])
        twice["raw_positions"] = twice["raw_positions"][:-1]
        invalid = self.root / "invalid_raw_shape.npz"
        np.savez_compressed(invalid, **twice)
        with self.assertRaisesRegex(ValueError, "raw_positions"):
            load_motion(invalid)

    def test_processed_manifest_connects_cli_and_preserves_unprocessed_rows(self):
        fields = ["video_id", "original_source_id", "performer_id", "split", "video_path", "keypoints_path", "url", "notes"]
        rows = []
        for split in ("train", "val"):
            path = self.motion(split + ".npz", n=240)
            rows.append(dict(zip(fields, [split, "source_" + split, "person_" + split, split,
                                          "unused.mp4", str(path), "https://example.org/" + split, "원본 메모"])))
        test_row = dict(zip(fields, ["test", "source_test", "person_test", "test", "unavailable.mp4",
                                    "intentionally_missing_test.npz", "https://example.org/test", "테스트 미처리"]))
        rows.append(test_row)
        manifest = self.csv("manifest.csv", fields, rows)
        original_bytes = manifest.read_bytes()
        processed_manifest = self.root / "manifest_processed.csv"
        project_root = Path(__file__).resolve().parents[1]
        command = [sys.executable, "-m", "scripts.p1_2_post_processing", "--manifest", str(manifest),
                   "--output", str(self.root / "processed"), "--write-manifest", str(processed_manifest)]
        result = subprocess.run(command, cwd=project_root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        rewritten = read_manifest(processed_manifest)
        self.assertEqual(manifest.read_bytes(), original_bytes)
        self.assertEqual(rewritten[-1], test_row)
        self.assertFalse((self.root / "processed" / "test.npz").exists())
        for original, updated in zip(rows[:2], rewritten[:2]):
            self.assertTrue(Path(updated["keypoints_path"]).is_file())
            self.assertNotEqual(updated["keypoints_path"], original["keypoints_path"])
            self.assertEqual({k: v for k, v in updated.items() if k != "keypoints_path"},
                             {k: v for k, v in original.items() if k != "keypoints_path"})
        annotations = self.csv("segments.csv", ["video_id", "start_sec", "end_sec", "label", "status"],
            [{"video_id": split, "start_sec": i * 2, "end_sec": (i + 1) * 2, "label": label, "status": "confirmed"}
             for split in ("train", "val") for i, label in enumerate(("block", "kick", "punch", "background"))])
        command = [sys.executable, "-m", "scripts.p2_create_dataset", "--manifest", str(processed_manifest),
                   "--annotations", str(annotations), "--output", str(self.root / "dataset")]
        result = subprocess.run(command, cwd=project_root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        with np.load(self.root / "dataset" / "dataset.npz", allow_pickle=False) as dataset:
            self.assertEqual(set(dataset["y_train"]), {0, 1, 2, 3})
            self.assertNotIn("X_test", dataset.files)


if __name__ == "__main__":
    unittest.main()
