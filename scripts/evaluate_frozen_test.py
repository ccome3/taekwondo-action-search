"""Evaluate the frozen baseline and selected model, with no test-driven selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_frozen_training import sha256, verify_inputs
from scripts.validate_frozen_experiments import group_summary
from taekwondo.data import resolve_path
from taekwondo.evaluation import (LABELS, read_annotations, evaluate_prediction, aggregate_evaluations,
                                  validate_prediction_split, write_json, write_csv, plot_confusion_matrix)
from taekwondo.predict import predict_video, save_result
from taekwondo.timeline_metrics import duration_classification_metrics, aggregate_duration_metrics, plot_duration_confusion


def verify_test_annotations(root, annotations, freeze, expected_ids):
    reference = json.loads((root / "test_annotation_reference.json").read_text(encoding="utf-8"))
    if reference["historical_full_annotation_sha256"] != freeze["annotations_sha256"]:
        raise ValueError("Test annotation reference belongs to a different original experiment")
    expected = {row["video_id"]: row for row in reference["per_video"]}
    if set(expected) != set(expected_ids):
        raise ValueError("Test annotation reference has different videos")
    signatures = []
    for video in sorted(expected):
        truth = sorted((row for row in annotations if row["video_id"] == video and row["status"] == "confirmed"),
                       key=lambda row: row["start_sec"])
        signature = [[video, float(row["start_sec"]), float(row["end_sec"]), row["label"]] for row in truth]
        if signature != expected[video]["annotation_intervals"]:
            raise ValueError(f"Confirmed test annotation intervals changed: {video}")
        digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        if digest != expected[video]["annotation_time_sha256"]:
            raise ValueError(f"Historical test annotation fingerprint changed: {video}")
        signatures.append((video, digest))
    digest = hashlib.sha256(json.dumps(signatures, separators=(",", ":")).encode()).hexdigest()
    if digest != reference["annotation_time_sha256"]:
        raise ValueError("Historical test annotation aggregate changed")


def run(root, annotations_path):
    root, annotations_path = Path(root).resolve(), Path(annotations_path).resolve()
    plan, manifest = verify_inputs(root)
    selection_path = root / "selection_freeze.json"
    selection = json.loads(selection_path.read_text())
    protocol_path = root / "test_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    freeze = json.loads((root / "inputs/input_freeze.json").read_text())
    if selection["status"] != "frozen_from_validation_before_test":
        raise ValueError("Model/settings must be frozen before test evaluation")
    if protocol["selection_freeze_sha256"] != sha256(selection_path):
        raise ValueError("Selection changed after test protocol was frozen")
    settings = protocol["search_settings_for_both_conditions"]
    if settings != {"confidence": .5, "min_duration_sec": selection["selected_min_duration_sec"], "merge_gap_sec": 0.}:
        raise ValueError("Test settings differ from the pre-test protocol")
    test_manifest = [row for row in manifest if row["split"] == "test"]
    expected = {row["video_id"]: row for row in freeze["sources"] if row["split"] == "test"}
    if {row["video_id"] for row in test_manifest} != set(expected):
        raise ValueError("Test source membership changed")
    for source in test_manifest:
        if sha256(resolve_path(source["keypoints_path"])) != expected[source["video_id"]]["keypoints_sha256"]:
            raise ValueError("Test keypoints changed after input freezing")
    annotations = [row for row in read_annotations(annotations_path) if row["video_id"] in expected]
    verify_test_annotations(root, annotations, freeze, expected)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    selected = selection["selected_experiment"]
    conditions = list(dict.fromkeys([plan["experiments"][0]["name"], selected]))
    tasks = [(selected, selection["representative_seed"])]
    tasks += [(name, seed) for name in conditions for seed in plan["seeds"] if (name, seed) not in tasks]
    all_rows = []
    for name, seed in tasks:
        print(f"Frozen test: {name} seed {seed}", flush=True)
        checkpoint = root / "runs" / name / f"seed_{seed}" / "best.pt"
        expected_checkpoint = next(row["sha256"] for row in selection["checkpoint_sha256"][name] if row["seed"] == seed)
        if sha256(checkpoint) != expected_checkpoint:
            raise ValueError("Frozen checkpoint bytes changed")
        output = checkpoint.parent / "test"
        window_results, duration_results, records = [], [], []
        for source in test_manifest:
            video_id = source["video_id"]
            output_path = output / "predictions" / f"{video_id}.json"
            if output_path.exists():
                prediction = json.loads(output_path.read_text())
                if prediction["metadata"]["checkpoint_sha256"] != expected_checkpoint or prediction["metadata"]["search_settings"] != settings:
                    raise ValueError("Cached test prediction does not match frozen model/settings")
                if prediction["metadata"]["keypoints_sha256"] != expected[video_id]["keypoints_sha256"]:
                    raise ValueError("Cached test prediction uses different source keypoints")
            else:
                prediction = predict_video(checkpoint, resolve_path(source["keypoints_path"]),
                    video_path=source["video_path"], video_id=video_id, device="cpu", **settings)
                prediction["metadata"]["keypoints_path"] = source["keypoints_path"]
                prediction["metadata"]["selection_freeze_sha256"] = sha256(selection_path)
                prediction["metadata"]["test_protocol_sha256"] = sha256(protocol_path)
                save_result(prediction, output_path)
            validate_prediction_split(prediction, plan["split_hash"])
            truth = [row for row in annotations if row["video_id"] == video_id]
            window_results.append(evaluate_prediction(prediction, truth, iou_threshold=.5,
                                    window_label_purity=.8, allow_partial_annotations=True))
            duration_results.append(duration_classification_metrics(prediction, truth))
            records.append({"video_id": video_id, "prediction_path": str(output_path), "prediction_sha256": sha256(output_path)})
        windows, duration = aggregate_evaluations(window_results), aggregate_duration_metrics(duration_results)
        for result in (windows, duration):
            result.update(split="test", split_hash=plan["split_hash"], frozen_test_evaluation=True,
                          test_used_for_selection=False, search_settings=settings)
        write_json(output / "window_and_event_metrics.json", windows)
        write_json(output / "duration_metrics.json", duration)
        write_json(output / "per_video_events.json", window_results)
        write_json(output / "provenance.json", {"checkpoint_sha256": expected_checkpoint, "predictions": records,
                   "selection_freeze_sha256": sha256(selection_path), "test_protocol_sha256": sha256(protocol_path)})
        write_csv(output / "window_predictions.csv", [row for item in window_results for row in item["window_predictions"]])
        plot_duration_confusion(duration["confusion_matrix_seconds"], output / "duration_confusion.png")
        for key in ("model_on_valid_windows", "model_with_pose_abstentions", "operating_with_abstentions"):
            m = windows[key]
            plot_confusion_matrix(m["confusion_matrix"], LABELS, output / f"{key}_confusion.png", column_labels=m["confusion_columns"])
        all_rows.append({"experiment": name, "seed": seed,
            "duration_macro_f1": duration["macro_f1"], "duration_accuracy": duration["accuracy"],
            "duration_coverage": duration["coverage"], "scored_duration_sec": duration["scored_duration_sec"],
            "annotation_time_sha256": duration["annotation_time_sha256"],
            "event_f1": windows["events"]["overall"]["f1"], "event_macro_f1": windows["events"]["macro_f1"],
            "min_duration_sec": settings["min_duration_sec"], "evaluation": str(output),
            "window_operating_accuracy": windows["operating_with_abstentions"]["accuracy"],
            "window_operating_macro_f1": windows["operating_with_abstentions"]["macro_f1"],
            "window_valid_count": windows["model_on_valid_windows"]["n_samples"],
            "window_scored_count": windows["operating_with_abstentions"]["n_samples"],
            "window_valid_accuracy": windows["model_on_valid_windows"]["accuracy"],
            "window_valid_macro_f1": windows["model_on_valid_windows"]["macro_f1"]})
        print(f"Completed frozen test {name} seed {seed}", flush=True)
    if len({row["annotation_time_sha256"] for row in all_rows}) != 1:
        raise ValueError("Test models were scored on different confirmed source-time regions")
    groups = []
    for name in conditions:
        rows = sorted([row for row in all_rows if row["experiment"] == name], key=lambda row: plan["seeds"].index(row["seed"]))
        group = group_summary(name, rows)
        for key in ("window_operating_accuracy", "window_operating_macro_f1", "window_valid_accuracy", "window_valid_macro_f1"):
            values = np.asarray([row[key] for row in rows], dtype=float)
            group[key + "_mean"], group[key + "_std"] = float(values.mean()), float(values.std(ddof=0))
        groups.append(group)
    summary = {"scope": "frozen final test; no model, epoch, seed or setting selection uses these outcomes",
               "selection_freeze_sha256": sha256(selection_path), "test_protocol_sha256": sha256(protocol_path),
               "selected_experiment": selected, "representative_seed_from_validation": selection["representative_seed"],
               "global_search_settings": settings, "groups": groups,
               "annotation_time_sha256": all_rows[0]["annotation_time_sha256"],
               "scored_test_duration_sec": all_rows[0]["scored_duration_sec"],
               "window_comparison_note": "Window lengths and pose-quality subsets differ. Use fixed-time metrics for direct model comparison.",
               "test_used_for_selection": False}
    write_json(root / "test_comparison.json", summary)
    write_csv(root / "test_runs.csv", all_rows)
    write_csv(root / "test_groups.csv", [{k: v for k, v in row.items() if k not in {"runs", "seeds"}} for row in groups])
    print(json.dumps({"test_completed": True, "conditions": conditions, "selected_experiment_unchanged": selected}, indent=2), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.experiment_root, args.annotations)


if __name__ == "__main__":
    main()
