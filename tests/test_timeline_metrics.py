import copy
import unittest

import numpy as np

from taekwondo.evaluation import LABELS
from taekwondo.timeline_metrics import duration_classification_metrics, aggregate_duration_metrics


def prediction(cells, video_id="unit", duration=2.):
    return {"video_id": video_id, "duration_sec": duration, "labels": LABELS, "timeline": cells}


def target(start, end, label, status="confirmed"):
    return {"start_sec": start, "end_sec": end, "label": label, "status": status}


def cell(start, end, label, valid=True):
    return {"start_sec": start, "end_sec": end, "label": label, "valid": valid}


class TimelineMetricTests(unittest.TestCase):
    def test_exact_intersections_include_abstained_time(self):
        result = duration_classification_metrics(prediction([
            cell(0, .5, "block"), cell(.5, 1.5, "punch"), cell(1.5, 2, "unknown")]),
            [target(0, 1, "block"), target(1, 2, "punch")])
        self.assertAlmostEqual(result["accuracy"], .5)
        self.assertAlmostEqual(result["coverage"], .75)
        self.assertAlmostEqual(result["confusion_matrix_seconds"][0][0], .5)
        self.assertAlmostEqual(result["confusion_matrix_seconds"][0][2], .5)
        self.assertAlmostEqual(result["confusion_matrix_seconds"][2][4], .5)

    def test_window_partition_does_not_change_duration_metric(self):
        truth = [target(.13, .87, "block"), target(1.12, 1.83, "kick")]
        coarse = prediction([cell(0, 1, "block"), cell(1, 2, "kick")])
        fine = prediction([cell(0, .5, "block"), cell(.5, 1, "block"), cell(1, 1.5, "kick"), cell(1.5, 2, "kick")])
        a, b = [duration_classification_metrics(p, truth) for p in [coarse, fine]]
        np.testing.assert_allclose(a["confusion_matrix_seconds"], b["confusion_matrix_seconds"])
        self.assertEqual(a["annotation_time_sha256"], b["annotation_time_sha256"])
        self.assertAlmostEqual(a["scored_duration_sec"], 1.45)

    def test_unannotated_and_uncertain_time_excluded(self):
        result = duration_classification_metrics(prediction([cell(0, 2, "kick")]),
            [target(.2, .8, "kick"), target(.9, 1.1, "punch", "uncertain")])
        self.assertAlmostEqual(result["scored_duration_sec"], .6)
        self.assertEqual(result["accuracy"], 1.)

    def test_uncovered_time_and_invalid_pose_are_unknown(self):
        result = duration_classification_metrics(prediction([cell(.5, 1, "block", False)]), [target(0, 2, "block")])
        self.assertEqual(result["coverage"], 0.)
        self.assertEqual(result["accuracy"], 0.)
        self.assertEqual(result["confusion_matrix_seconds"][0][4], 2.)

    def test_overlapping_timeline_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            duration_classification_metrics(prediction([cell(0, 1, "block"), cell(.5, 2, "kick")]), [target(0, 2, "block")])

    def test_rounded_zero_length_cell_has_no_duration(self):
        result = duration_classification_metrics(prediction([cell(0, 0, "unknown"), cell(0, 2, "block")]), [target(0, 2, "block")])
        self.assertEqual(result["accuracy"], 1.)
        self.assertEqual(result["scored_duration_sec"], 2.)
        self.assertEqual(result["zero_duration_cells_ignored"], 1)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            duration_classification_metrics(prediction([cell(1, 0, "unknown")]), [target(0, 2, "block")])

    def test_pooled_durations_and_source_identity(self):
        a = duration_classification_metrics(prediction([cell(0, 2, "block")], "a"), [target(0, 2, "block")])
        b = duration_classification_metrics(prediction([], "b", 1), [target(0, 1, "kick")])
        pooled = aggregate_duration_metrics([a, b])
        self.assertAlmostEqual(pooled["accuracy"], 2/3)
        self.assertAlmostEqual(pooled["mean_video_accuracy"], .5)
        self.assertEqual(pooled["n_original_videos"], 2)
        self.assertEqual(pooled["scored_duration_sec"], 3.)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            aggregate_duration_metrics([a, copy.deepcopy(a)])


if __name__ == "__main__":
    unittest.main()
