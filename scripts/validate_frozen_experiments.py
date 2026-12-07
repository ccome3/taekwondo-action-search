"""Validation-only comparison and predeclared selection; never opens test keypoints."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from scripts.run_frozen_training import sha256, verify_inputs
from taekwondo.data import resolve_path
from taekwondo.evaluation import (aggregate_evaluations, evaluate_prediction, read_annotations,
                                  validate_prediction_split, write_json, write_csv, plot_confusion_matrix, LABELS)
from taekwondo.predict import predict_video, save_result, merge_segments
from taekwondo.timeline_metrics import (duration_classification_metrics, aggregate_duration_metrics,
                                       plot_duration_confusion)


def choose_by_metrics(rows, primary, secondary, tolerance=1e-9):
    """Stable input order resolves a remaining numerical tie."""
    if not rows:
        raise ValueError("No completed candidates to select")
    highest = max(float(row[primary]) for row in rows)
    tied = [row for row in rows if highest - float(row[primary]) <= tolerance]
    second = max(float(row[secondary]) for row in tied)
    return next(row for row in tied if second - float(row[secondary]) <= tolerance)


def evaluate_predictions(root, experiment, seed, manifest, annotations, plan, minimum_duration=.2):
    run = root / "runs" / experiment / f"seed_{seed}"
    checkpoint = run / "best.pt"
    base = run / "validation"
    output = base if minimum_duration == .2 else run / "validation_min_duration_0p75"
    output.mkdir(parents=True, exist_ok=True)
    window_results, duration_results, prediction_records = [], [], []
    expected_hash = plan["split_hash"]
    for source in manifest:
        if source["split"] != "val":
            continue
        identity = source["video_id"]
        prediction_path = output / "predictions" / f"{identity}.json"
        if minimum_duration == .2:
            if prediction_path.exists():
                prediction = json.loads(prediction_path.read_text())
                if prediction["metadata"]["checkpoint_sha256"] != sha256(checkpoint):
                    raise ValueError("Existing prediction checkpoint changed")
                if prediction["metadata"]["search_settings"] != {"confidence": .5, "min_duration_sec": .2, "merge_gap_sec": 0.}:
                    raise ValueError("Existing prediction search settings changed")
            else:
                prediction = predict_video(checkpoint, resolve_path(source["keypoints_path"]),
                    video_path=source["video_path"], video_id=identity, device="cpu", confidence=.5,
                    min_duration_sec=.2, merge_gap_sec=0.)
                save_result(prediction, prediction_path)
        else:
            if minimum_duration != .75:
                raise ValueError("Only predeclared search durations .2 and .75 are allowed")
            original_path = base / "predictions" / f"{identity}.json"
            original = json.loads(original_path.read_text())
            prediction = copy.deepcopy(original)
            prediction["segments"] = merge_segments(prediction["timeline"], min_duration_sec=.75, merge_gap_sec=0.)
            prediction["metadata"]["search_settings"]["min_duration_sec"] = .75
            prediction["metadata"]["search_replay_source_sha256"] = sha256(original_path)
            assert prediction["windows"] == original["windows"] and prediction["timeline"] == original["timeline"]
            save_result(prediction, prediction_path)
        validate_prediction_split(prediction, expected_hash)
        ground_truth = [row for row in annotations if row["video_id"] == identity]
        window_results.append(evaluate_prediction(prediction, ground_truth, iou_threshold=.5,
                               window_label_purity=.8, allow_partial_annotations=True))
        duration_results.append(duration_classification_metrics(prediction, ground_truth))
        prediction_records.append({"video_id": identity, "prediction_path": str(prediction_path),
                                   "prediction_sha256": sha256(prediction_path)})
    window_summary = aggregate_evaluations(window_results)
    duration_summary = aggregate_duration_metrics(duration_results)
    window_summary.update(split="val", split_hash=expected_hash, test_evaluated=False)
    duration_summary.update(split="val", split_hash=expected_hash, test_evaluated=False,
                            selection_metric="duration-weighted operating Macro-F1 on fixed confirmed time")
    write_json(output / "window_and_event_metrics.json", window_summary)
    write_json(output / "duration_metrics.json", duration_summary)
    write_json(output / "per_video_events.json", window_results)
    write_json(output / "provenance.json", {"checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
               "predictions": prediction_records, "search_settings": {"confidence": .5, "min_duration_sec": minimum_duration, "merge_gap_sec": 0.},
               "test_evaluated": False})
    write_csv(output / "window_predictions.csv", [row for result in window_results for row in result["window_predictions"]])
    if minimum_duration == .2:
        plot_duration_confusion(duration_summary["confusion_matrix_seconds"], output / "duration_confusion.png")
        m = window_summary["operating_with_abstentions"]
        plot_confusion_matrix(m["confusion_matrix"], LABELS, output / "window_confusion.png", column_labels=m["confusion_columns"])
    else:
        original_duration = json.loads((base / "duration_metrics.json").read_text())
        original_window = json.loads((base / "window_and_event_metrics.json").read_text())
        for key in ("accuracy", "macro_f1", "coverage", "confusion_matrix_seconds"):
            assert duration_summary[key] == original_duration[key], key
        for key in ("model_on_valid_windows", "model_with_pose_abstentions", "operating_with_abstentions"):
            assert window_summary[key] == original_window[key], key
    return {"experiment": experiment, "seed": seed, "duration_macro_f1": duration_summary["macro_f1"],
            "duration_accuracy": duration_summary["accuracy"], "duration_coverage": duration_summary["coverage"],
            "scored_duration_sec": duration_summary["scored_duration_sec"],
            "annotation_time_sha256": duration_summary["annotation_time_sha256"],
            "event_f1": window_summary["events"]["overall"]["f1"],
            "event_macro_f1": window_summary["events"]["macro_f1"],
            "min_duration_sec": minimum_duration, "checkpoint": str(checkpoint), "evaluation": str(output)}


def group_summary(name, rows):
    result = {"experiment": name, "seeds": [row["seed"] for row in rows], "runs": rows,
              "std_definition": "population standard deviation across fixed-split seeds, ddof=0"}
    for key in ("duration_macro_f1", "duration_accuracy", "duration_coverage", "event_f1", "event_macro_f1"):
        values = np.asarray([row[key] for row in rows], dtype=float)
        result[key + "_mean"], result[key + "_std"] = float(values.mean()), float(values.std(ddof=0))
    return result


def run(root):
    root = Path(root).resolve()
    plan, manifest = verify_inputs(root)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    annotations = read_annotations(root / "inputs/segments_trainval.csv")
    allowed = {row["video_id"] for row in manifest if row["split"] in {"train", "val"}}
    if any(row["video_id"] not in allowed for row in annotations):
        raise ValueError("Frozen working annotations include held-out video IDs")
    groups, all_rows = [], []
    for experiment in plan["experiments"]:
        name = experiment["name"]
        status = json.loads((root / "runs" / name / "status.json").read_text())
        if status["status"] != "completed" or status["completed_seeds"] != plan["seeds"]:
            raise ValueError(f"All predeclared seeds must finish before comparison: {name}")
        rows = []
        for seed in plan["seeds"]:
            print(f"Validating {name} seed {seed}, min_duration=.2", flush=True)
            rows.append(evaluate_predictions(root, name, seed, manifest, annotations, plan))
        groups.append(group_summary(name, rows))
        all_rows.extend(rows)
    if len({row["annotation_time_sha256"] for row in all_rows}) != 1:
        raise ValueError("Models were not scored on identical confirmed source-time regions")
    if not np.allclose([row["scored_duration_sec"] for row in all_rows], all_rows[0]["scored_duration_sec"], atol=1e-7, rtol=0):
        raise ValueError("Total scored time differs across input window configurations")
    tolerance = float(plan["selection"]["tie_tolerance"])
    winner = choose_by_metrics(groups, "duration_macro_f1_mean", "event_f1_mean", tolerance)
    chosen_name = winner["experiment"]
    dataset_qc = json.loads((root / "dataset_qc.json").read_text())
    if not dataset_qc["experiments"][chosen_name]["source_minimums_for_selected_model"]:
        raise ValueError("Metric winner lacks five accepted source videos for an action; collect data, do not silently rerank")
    alternative = [evaluate_predictions(root, chosen_name, seed, manifest, annotations, plan, .75) for seed in plan["seeds"]]
    alternate_group = group_summary(chosen_name, alternative)
    use_alternative = alternate_group["event_f1_mean"] > winner["event_f1_mean"] + tolerance
    selected_duration, representative_rows = (.75, alternative) if use_alternative else (.2, winner["runs"])
    representative = choose_by_metrics(representative_rows, "duration_macro_f1", "event_f1", tolerance)
    checkpoints = {}
    for name in dict.fromkeys([plan["experiments"][0]["name"], chosen_name]):
        checkpoints[name] = [{"seed": seed, "path": str(root / "runs" / name / f"seed_{seed}" / "best.pt"),
                              "sha256": sha256(root / "runs" / name / f"seed_{seed}" / "best.pt")} for seed in plan["seeds"]]
    selection = {"status": "frozen_from_validation_before_test", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                 "input_freeze_sha256": plan["input_freeze_sha256"], "plan_sha256": sha256(root / "experiment_plan.json"),
                 "split_hash": plan["split_hash"], "selected_experiment": chosen_name,
                 "selected_min_duration_sec": selected_duration, "representative_seed": representative["seed"],
                 "representative_checkpoint": representative["checkpoint"],
                 "selection_protocol": plan["selection"], "variant_comparison_at_min_duration_0p2": groups,
                 "search_duration_comparison": [{"min_duration_sec": .2, "event_f1_mean": winner["event_f1_mean"]},
                                                {"min_duration_sec": .75, "event_f1_mean": alternate_group["event_f1_mean"]}],
                 "selected_search_runs": representative_rows, "checkpoint_sha256": checkpoints,
                 "annotation_time_sha256": all_rows[0]["annotation_time_sha256"],
                 "scored_validation_duration_sec": all_rows[0]["scored_duration_sec"],
                 "test_evaluated": False, "test_sources_opened": False}
    selection_path = root / "selection_freeze.json"
    if selection_path.exists():
        previous = json.loads(selection_path.read_text())
        for key in ("selected_experiment", "selected_min_duration_sec", "representative_seed", "plan_sha256", "checkpoint_sha256"):
            if previous[key] != selection[key]:
                raise ValueError("Existing final selection changed; preserve the frozen decision")
        selection = previous
    else:
        write_json(selection_path, selection)
    write_json(root / "validation_comparison.json", {"groups": groups, "search_alternative": alternate_group,
               "selection": selection, "test_evaluated": False})
    write_csv(root / "validation_runs.csv", all_rows)
    write_csv(root / "validation_groups.csv", [{k: v for k, v in row.items() if k not in {"runs", "seeds"}} for row in groups])
    print(json.dumps({key: selection[key] for key in ["selected_experiment", "selected_min_duration_sec", "representative_seed", "test_evaluated"]}, indent=2), flush=True)
    return selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.experiment_root)


if __name__ == "__main__":
    main()
