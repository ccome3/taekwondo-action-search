import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from taekwondo.models import LABELS, build_model, count_parameters
from taekwondo.training import load_training_data, resolve_config, set_reproducible_seed, train_experiment


class ModelTests(unittest.TestCase):
    def setUp(self):
        set_reproducible_seed(42)

    def test_supplied_mlp_architecture(self):
        model = build_model({"architecture": "mlp"})
        layers = [layer for layer in model.network if isinstance(layer, nn.Linear)]
        self.assertEqual([(layer.in_features, layer.out_features) for layer in layers],
                         [(2970, 128), (128, 64), (64, 4)])
        self.assertEqual(count_parameters(model), 388804)
        self.assertEqual(tuple(model(torch.randn(2, 30, 99)).shape), (2, 4))

    def test_temporal_cnn_and_velocity_backward(self):
        for features in (99, 198):
            model = build_model({"architecture": "temporal_cnn", "input_features": features})
            output = model(torch.randn(4, 30, features))
            nn.functional.cross_entropy(output, torch.arange(4)).backward()
            self.assertEqual(tuple(output.shape), (4, 4))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            if features == 99:
                self.assertEqual(count_parameters(model), 22340)

    def test_checkpoint_safe_roundtrip(self):
        for architecture in ("mlp", "temporal_cnn"):
            model = build_model({"architecture": architecture}).eval()
            x = torch.randn(3, 30, 99)
            buffer = io.BytesIO()
            torch.save({"model_config": model.model_config, "state_dict": model.state_dict()}, buffer)
            buffer.seek(0)
            checkpoint = torch.load(buffer, weights_only=True, map_location="cpu")
            loaded = build_model(checkpoint["model_config"]).eval()
            loaded.load_state_dict(checkpoint["state_dict"])
            torch.testing.assert_close(model(x), loaded(x), rtol=0, atol=0)

    def test_shapes_and_unknown_architecture_fail_clearly(self):
        for architecture in ("mlp", "temporal_cnn"):
            with self.assertRaisesRegex(ValueError, "Expected"):
                build_model({"architecture": architecture})(torch.randn(2, 29, 99))
        with self.assertRaisesRegex(ValueError, "Unknown architecture"):
            build_model({"architecture": "not_a_model"})

    def test_seed_controls_initialization(self):
        first = build_model({}).state_dict()
        set_reproducible_seed(42)
        second = build_model({}).state_dict()
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]))
        set_reproducible_seed(2026)
        third = build_model({}).state_dict()
        self.assertFalse(torch.equal(first["network.1.weight"], third["network.1.weight"]))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(101)
        self.arrays = {}
        for split in ("train", "val"):
            y = np.tile(np.arange(4, dtype=np.int64), 2)
            x = rng.normal(0, .05, (8, 30, 99)).astype(np.float32)
            for i, label in enumerate(y):
                x[i, :, label] += 1
            self.arrays.update({f"X_{split}": x, f"y_{split}": y,
                                f"video_ids_{split}": np.asarray([f"{split}_{i}" for i in range(8)], dtype="U20"),
                                f"start_sec_{split}": np.zeros(8), f"end_sec_{split}": np.ones(8)})
        # Decoding this member with allow_pickle=False would fail: training must ignore it.
        self.arrays["X_test"] = np.asarray([{"unread_test_sentinel": True}], dtype=object)
        self.metadata = {"labels": list(LABELS), "preprocessing": {
            "window_frames": 30, "target_fps": 30, "stride_frames": 15,
            "feature_mode": "normalized", "min_visibility": .5,
            "min_valid_ratio": .8, "max_gap_sec": .15, "smoothing": "none"},
            "split_hash": "synthetic_unit_test_split", "dataset_kind": "synthetic_unit_test"}
        self.dataset = self.root / "dataset.npz"
        self.write_fixture()

    def tearDown(self):
        self.temp.cleanup()

    def write_fixture(self):
        np.savez_compressed(self.dataset, **self.arrays)
        (self.root / "metadata.json").write_text(json.dumps(self.metadata), encoding="utf-8")

    def test_no_test_arrays_decoded(self):
        arrays, metadata = load_training_data(self.dataset)
        self.assertEqual(set(arrays), {"train", "val"})
        self.assertEqual(metadata["dataset_kind"], "synthetic_unit_test")

    def test_training_validation_leakage_rejected(self):
        self.arrays["video_ids_val"][0] = self.arrays["video_ids_train"][0]
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "same video_id"):
            load_training_data(self.dataset)

    def test_nonfinite_features_rejected(self):
        self.arrays["X_train"][0, 0, 0] = np.nan
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "finite"):
            load_training_data(self.dataset)

    def test_label_mapping_and_feature_metadata_rejected(self):
        self.metadata["labels"] = list(reversed(LABELS))
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "labels"):
            load_training_data(self.dataset)
        self.metadata["labels"] = list(LABELS)
        self.metadata["preprocessing"]["feature_mode"] = "normalized_velocity"
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "feature dimension"):
            load_training_data(self.dataset)

    def test_selection_config_never_accepts_test_metric(self):
        with self.assertRaisesRegex(ValueError, "validation|val_"):
            resolve_config({"selection_metric": "test_accuracy"})
        with self.assertRaisesRegex(ValueError, "Repeated seeds"):
            resolve_config({"seeds": [42, 42]})
        self.assertEqual(resolve_config()["seeds"], [42, 2026, 3407])

    def test_training_artifacts_selection_and_reproducibility(self):
        config = {"epochs": 2, "batch_size": 4, "seeds": [42], "device": "cpu"}
        with contextlib.redirect_stdout(io.StringIO()):
            summary = train_experiment(self.dataset, self.root / "run_a", config)
            repeated = train_experiment(self.dataset, self.root / "run_b", config)
        self.assertEqual(summary["validation_summary"], repeated["validation_summary"])
        run = self.root / "run_a" / "seed_42"
        for name in ("config.json", "history.csv", "history.json", "metrics.json", "best.pt",
                     "train_predictions.csv", "val_predictions.csv", "classification_report_val.json",
                     "confusion_matrix_train.png", "confusion_matrix_val.png", "learning_curves.png"):
            self.assertTrue((run / name).is_file(), name)
        history = json.loads((run / "history.json").read_text())
        best = max(history, key=lambda row: (row["val_macro_f1"], -row["val_loss"]))
        checkpoint = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
        self.assertEqual(checkpoint["epoch"], best["epoch"])
        self.assertEqual(checkpoint["labels"], list(LABELS))
        self.assertEqual(checkpoint["dataset_kind"], "synthetic_unit_test")
        self.assertAlmostEqual(checkpoint["metrics"]["val"]["macro_f1"], best["val_macro_f1"])
        repeat_checkpoint = torch.load(self.root / "run_b" / "seed_42" / "best.pt", weights_only=True)
        for key in checkpoint["state_dict"]:
            self.assertTrue(torch.equal(checkpoint["state_dict"][key], repeat_checkpoint["state_dict"][key]))
        self.assertFalse(summary["test_evaluated"])
        self.assertFalse(json.loads((self.root / "run_a" / "status.json").read_text())["test_arrays_read"])
        with self.assertRaises(FileExistsError):
            train_experiment(self.dataset, self.root / "run_a", config)

    def test_temporal_training_with_three_seeds(self):
        with contextlib.redirect_stdout(io.StringIO()):
            summary = train_experiment(self.dataset, self.root / "cnn", {
                "architecture": "temporal_cnn", "epochs": 1,
                "class_weight": "balanced", "device": "cpu"})
        self.assertEqual(summary["seeds"], [42, 2026, 3407])
        self.assertEqual(len(summary["runs"]), 3)
        values = [row["val"]["macro_f1"] for row in summary["runs"]]
        self.assertAlmostEqual(summary["validation_summary"]["macro_f1"]["std"], np.std(values, ddof=0))


if __name__ == "__main__":
    unittest.main()
