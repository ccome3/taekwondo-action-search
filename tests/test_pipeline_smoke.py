"""Synthetic code integration only: these fixtures are NOT Taekwondo evidence."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class PipelineSmokeTest(unittest.TestCase):
    def test_p1_2_to_p4_cli_contract(self):
        with tempfile.TemporaryDirectory(prefix="synthetic_code_test_") as directory:
            temporary = Path(directory)
            manifest_rows, annotations = [], []
            labels = ["block", "kick", "punch", "background"]
            for split in ("train", "val"):
                for class_id, label in enumerate(labels):
                    video_id = f"synthetic_{split}_{label}"
                    t = np.arange(120) / 30
                    p = np.zeros((120, 33, 3), np.float32)
                    p[:, :, 0] = np.arange(33)[None] / 100
                    p[:, 11:13, 1] = .5
                    p[:, 13 + class_id, class_id % 3] += .1 * np.sin(2 * np.pi * t + (split == "val") * .1)
                    cuts = np.zeros(120, bool)
                    cuts[0] = True
                    raw = temporary / (video_id + "_raw.npz")
                    processed = temporary / (video_id + ".npz")
                    np.savez_compressed(raw, positions=p, timestamps=t, visibility=np.ones((120, 33), np.float32), cuts=cuts, fps=30)
                    self.run_cli("scripts.p1_2_post_processing", "--input", str(raw), "--output", str(processed))
                    manifest_rows.append({"video_id": video_id, "original_source_id": video_id,
                                          "performer_id": video_id, "split": split,
                                          "video_path": "synthetic_fixture_has_no_video.mp4", "keypoints_path": str(processed)})
                    annotations.append({"video_id": video_id, "start_sec": 0, "end_sec": 4,
                                        "label": label, "status": "confirmed"})
            manifest, annotation_file = temporary / "manifest.csv", temporary / "segments.csv"
            for path, rows in ((manifest, manifest_rows), (annotation_file, annotations)):
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            dataset = temporary / "dataset" / "dataset.npz"
            self.run_cli("scripts.p2_create_dataset", "--manifest", str(manifest), "--annotations", str(annotation_file), "--output", str(dataset))
            metadata_path = dataset.with_name("metadata.json")
            metadata = json.loads(metadata_path.read_text())
            metadata["dataset_kind"] = "synthetic_smoke_test"
            metadata["warning"] = "Temporary artificial arrays validate code only; not project training or performance evidence."
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            config = temporary / "train_config.json"
            config.write_text(json.dumps({"architecture": "mlp", "epochs": 2, "seeds": [42], "device": "cpu"}), encoding="utf-8")
            run = temporary / "synthetic_training_only"
            self.run_cli("scripts.p3_train_mlp", "--dataset", str(dataset), "--config", str(config), "--output", str(run))
            checkpoints = list(run.rglob("best*.pt")) + list(run.rglob("best*.pth"))
            self.assertEqual(len(checkpoints), 1)
            result_path = temporary / "synthetic_search_only.json"
            self.run_cli("scripts.p4_predict", "--checkpoint", str(checkpoints[0]), "--npz", manifest_rows[-1]["keypoints_path"], "--output", str(result_path), "--device", "cpu")
            result = json.loads(result_path.read_text())
            self.assertEqual(result["labels"], labels)
            self.assertGreater(len(result["windows"]), 0)
            self.assertEqual(result["duration_sec"], 4.0)
            self.assertTrue(all(0 <= row["start_sec"] < row["end_sec"] <= 4 for row in result["windows"]))
            self.assertEqual(result["metadata"]["split_hash"], metadata["split_hash"])
            with np.load(dataset, allow_pickle=False) as arrays:
                self.assertNotIn("X_test", arrays.files)

    def run_cli(self, module, *arguments):
        result = subprocess.run([sys.executable, "-m", module, *arguments], cwd=ROOT, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        self.assertEqual(result.returncode, 0, msg=f"{module} failed:\n{result.stdout}\n{result.stderr}")


if __name__ == "__main__":
    unittest.main()
