"""Small synthetic unit fixtures only; these are not project experiment results."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from taekwondo.evaluation import (
    LABELS, aggregate_evaluations, classification_metrics, evaluate_prediction,
    event_metrics, match_events, plot_confusion_matrix, plot_history, temporal_iou,
    manifest_split_hash, validate_prediction_split, write_csv,
)


def event(start, end, label="kick"):
    return {"start_sec": start, "end_sec": end, "label": label}


def annotation(start, end, label="kick", status="confirmed"):
    return {**event(start, end, label), "status": status, "video_id": "unit_fixture"}


def prediction():
    return {"video_id": "unit_fixture", "duration_sec": 4., "labels": LABELS,
            "windows": [
                {**event(0, 1, "background"), "confidence": .9, "probabilities": [.02, .03, .05, .9], "valid": True},
                {**event(1, 2, "kick"), "confidence": .9, "probabilities": [.02, .9, .05, .03], "valid": True},
                {**event(2, 3, "unknown"), "confidence": .4, "probabilities": [.2, .4, .2, .2], "valid": True},
                {**event(3, 4, "unknown"), "confidence": 0., "probabilities": [0., 0., 0., 0.], "valid": False},
            ], "segments": [event(1, 3)]}


class EvaluationTests(unittest.TestCase):
    def test_unknown_is_error_and_does_not_disappear_from_confusion(self):
        result = classification_metrics([0, 1, 2, 3], [0, 1, -1, 3])
        self.assertEqual(result["accuracy"], .75)
        self.assertEqual(result["coverage"], .75)
        self.assertEqual(sum(map(sum, result["confusion_matrix"])), 4)
        self.assertEqual(result["confusion_matrix"][2][-1], 1)
        self.assertEqual(result["classification_report"]["punch"]["recall"], 0.)
        self.assertEqual(result["covered_accuracy"], 1.)

    def test_iou_and_boundary(self):
        self.assertEqual(temporal_iou(event(0, 2), event(1, 3)), 1 / 3)
        scores = event_metrics([event(0, 1)], [event(0, 2)], 10, .5)
        self.assertEqual(scores["overall"]["true_positives"], 1)
        self.assertEqual(scores["overall"]["end_mae_sec"], 1.)

    def test_duplicate_detection_counts_false_positive(self):
        scores = event_metrics([event(1, 2), event(1, 2)], [event(1, 2)], 60)
        self.assertEqual(scores["overall"]["true_positives"], 1)
        self.assertEqual(scores["overall"]["false_positives"], 1)
        self.assertEqual(scores["overall"]["precision"], .5)
        self.assertEqual(scores["overall"]["false_positives_per_minute"], 1.)

    def test_wrong_class_cannot_match(self):
        scores = event_metrics([event(1, 2, "punch")], [event(1, 2, "block")], 30)
        self.assertEqual(scores["overall"]["true_positives"], 0)
        self.assertEqual(scores["overall"]["false_positives"], 1)
        self.assertEqual(scores["overall"]["false_negatives"], 1)
        self.assertIsNone(scores["overall"]["start_mae_sec"])

    def test_assignment_maximizes_number_of_valid_matches(self):
        # P0 can match either truth; P1 only T0. Greedy P0->T0 loses one match.
        matched = match_events([event(0, 3), event(0, 1.8)], [event(0, 2), event(1, 3)], .5)
        self.assertEqual(len(matched["matches"]), 2)

    def test_separate_classifier_quality_and_operating_abstention(self):
        annotations = [annotation(0, 1, "background"), annotation(1, 3), annotation(3, 4, "background")]
        result = evaluate_prediction(prediction(), annotations)
        self.assertEqual(result["model_on_valid_windows"]["accuracy"], 1.)
        self.assertEqual(result["model_with_pose_abstentions"]["accuracy"], .75)
        self.assertEqual(result["operating_with_abstentions"]["accuracy"], .5)
        self.assertEqual(result["operating_with_abstentions"]["abstentions"], 2)
        self.assertEqual(result["events"]["overall"]["f1"], 1.)
        summary = aggregate_evaluations([result])
        self.assertEqual(summary["n_original_videos"], 1)
        self.assertEqual(summary["model_on_valid_windows"]["n_samples"], 3)
        json.dumps(summary, allow_nan=False)

    def test_incomplete_annotations_fail_by_default(self):
        with self.assertRaisesRegex(ValueError, "unannotated"):
            evaluate_prediction(prediction(), [annotation(1, 3)])
        partial = evaluate_prediction(prediction(), [annotation(1, 3)], allow_partial_annotations=True)
        self.assertEqual(partial["annotation_coverage"], .5)
        self.assertEqual(partial["events"]["scored_duration_sec"], 2.)
        self.assertEqual(partial["excluded_ambiguous_or_unannotated_windows"], 2)

    def test_conflicting_annotations_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate_prediction(prediction(), [annotation(0, 3), annotation(2, 4, "punch")])

    def test_uncertain_intervals_cannot_overlap_each_other(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate_prediction(prediction(), [annotation(0, 1, "background"),
                annotation(1, 3, status="uncertain"), annotation(2, 4, status="uncertain")],
                allow_partial_annotations=True)

    def test_split_hash_rejects_reassigned_training_source(self):
        rows = [{"video_id": "a", "original_source_id": "source_a", "performer_id": "person_a", "split": "train"},
                {"video_id": "b", "original_source_id": "source_b", "performer_id": "person_b", "split": "val"}]
        original_hash = manifest_split_hash(rows)
        recorded = {"metadata": {"split_hash": original_hash}}
        validate_prediction_split(recorded, original_hash)
        self.assertEqual(original_hash, manifest_split_hash(list(reversed(rows))))
        changed = [dict(row) for row in rows]
        changed[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "frozen evaluation manifest"):
            validate_prediction_split(recorded, manifest_split_hash(changed))
        with self.assertRaisesRegex(ValueError, "split_hash"):
            validate_prediction_split({}, original_hash)

    def test_evaluation_cli_writes_reports_for_frozen_fixture(self):
        from scripts.evaluate import main
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = [{"video_id": "unit_fixture", "original_source_id": "source_a", "performer_id": "person_a", "split": "test", "video_path": "a.mp4", "keypoints_path": "a.npz"}]
            result = prediction()
            result["metadata"] = {"split_hash": manifest_split_hash(rows)}
            (folder / "prediction.json").write_text(json.dumps(result), encoding="utf-8")
            write_csv(folder / "manifest.csv", rows)
            write_csv(folder / "annotations.csv", [annotation(0, 1, "background"), annotation(1, 3), annotation(3, 4, "background")])
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--predictions", str(folder / "prediction.json"), "--manifest", str(folder / "manifest.csv"),
                      "--annotations", str(folder / "annotations.csv"), "--split", "test", "--allow-test", "--output", str(folder / "out")])
            saved = json.loads((folder / "out" / "summary.json").read_text())
            self.assertEqual(saved["split_hash"], manifest_split_hash(rows))
            self.assertTrue(saved["protocol"]["checkpoint_split_hash_verified"])
            self.assertEqual(saved["n_original_videos"], 1)
            self.assertTrue((folder / "out" / "operating_with_abstentions_confusion.png").exists())

    def test_evaluation_cli_rejects_changed_split_after_prediction(self):
        from scripts.evaluate import main
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = [{"video_id": "unit_fixture", "original_source_id": "source_a", "performer_id": "person_a", "split": "train", "video_path": "a.mp4", "keypoints_path": "a.npz"},
                    {"video_id": "b", "original_source_id": "source_b", "performer_id": "person_b", "split": "val", "video_path": "b.mp4", "keypoints_path": "b.npz"}]
            result = prediction()
            result["metadata"] = {"split_hash": manifest_split_hash(rows)}
            prediction_path = folder / "prediction.json"
            prediction_path.write_text(json.dumps(result), encoding="utf-8")
            rows[0]["split"] = "test"
            write_csv(folder / "manifest.csv", rows)
            write_csv(folder / "annotations.csv", [annotation(0, 4, "background")])
            with self.assertRaisesRegex(ValueError, "frozen evaluation manifest"):
                main(["--predictions", str(prediction_path), "--manifest", str(folder / "manifest.csv"),
                      "--annotations", str(folder / "annotations.csv"), "--split", "test", "--allow-test", "--output", str(folder / "out")])
            self.assertFalse((folder / "out").exists())

    def test_evaluation_cli_rejects_same_performer_across_sources(self):
        from scripts.evaluate import main
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.csv"
            rows = [{"video_id": "a", "original_source_id": "source_a", "performer_id": "same_person", "split": "train", "video_path": "a.mp4", "keypoints_path": "a.npz"},
                    {"video_id": "b", "original_source_id": "source_b", "performer_id": "same_person", "split": "test", "video_path": "b.mp4", "keypoints_path": "b.npz"}]
            write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, "performer leakage"):
                main(["--predictions", "unused.json", "--manifest", str(path), "--split", "test", "--allow-test", "--output", str(Path(temp)/"out")])

    def test_duplicate_video_cannot_inflate_source_count(self):
        annotations = [annotation(0, 1, "background"), annotation(1, 3), annotation(3, 4, "background")]
        result = evaluate_prediction(prediction(), annotations)
        with self.assertRaisesRegex(ValueError, "once"):
            aggregate_evaluations([result, result])

    def test_empty_predictions_preserve_missed_events(self):
        scores = event_metrics([], [event(2, 3)], 60)
        self.assertEqual(scores["overall"]["false_negatives"], 1)
        self.assertEqual(scores["overall"]["f1"], 0.)
        self.assertIsNone(classification_metrics([], [])["accuracy"])

    def test_seed_summary_uses_all_runs_and_excludes_synthetic_by_default(self):
        from scripts.summarize_runs import summarize
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "fixture_experiment"
            paths = []
            for seed, accuracy in [(42, .5), (2026, 1.)]:
                run = folder / f"seed_{seed}"
                run.mkdir(parents=True)
                metrics = {"seed": seed, "dataset_kind": "synthetic_unit_fixture",
                           "model_config": {"architecture": "mlp"}, "split_hash": "fixture",
                           "val": {"accuracy": accuracy, "macro_f1": accuracy, "loss": 1.}}
                path = run / "metrics.json"
                path.write_text(json.dumps(metrics), encoding="utf-8")
                paths.append(path)
            self.assertEqual(summarize(paths), ([], []))
            records, groups = summarize(paths, allow_synthetic=True)
            self.assertEqual(len(records), 2)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0]["val_accuracy_mean"], .75)
            self.assertEqual(groups[0]["val_accuracy_std"], .25)

    def test_plot_functions_write_readable_png(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            metrics = classification_metrics([0, 1], [0, -1])
            plot_confusion_matrix(metrics["confusion_matrix"], LABELS, folder / "matrix.png")
            plot_history([{"epoch": 1, "train_loss": 1., "val_loss": 1.2,
                           "train_accuracy": .5, "val_accuracy": .4,
                           "train_macro_f1": .45, "val_macro_f1": .3}], folder / "curves.png")
            self.assertGreater((folder / "matrix.png").stat().st_size, 1000)
            self.assertGreater((folder / "curves.png").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
