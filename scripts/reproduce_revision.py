"""Rebuild the frozen R1/R2/R3 train/validation experiments in a new directory."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from scripts.array_fingerprint import read_fingerprint, verify_arrays
from scripts.run_frozen_training import sha256
from scripts.validate_frozen_experiments import choose_by_metrics, group_summary
from taekwondo.data import ROOT, build_dataset, read_manifest, resolve_path, manifest_split_hash
from taekwondo.evaluation import (read_annotations, evaluate_prediction, aggregate_evaluations,
                                  validate_prediction_split, write_json)
from taekwondo.predict import predict_video, save_result
from taekwondo.timeline_metrics import duration_classification_metrics, aggregate_duration_metrics
from taekwondo.training import train_experiment


def verify_source(source):
    source = Path(source).resolve()
    plan = json.loads((source / "experiment_plan.json").read_text(encoding="utf-8"))
    freeze = json.loads((source / "inputs/input_freeze.json").read_text(encoding="utf-8"))
    if sha256(source / "inputs/input_freeze.json") != plan["input_freeze_sha256"]:
        raise ValueError(f"Input freeze changed: {source.name}")
    for filename, field in (("manifest.csv", "manifest_sha256"),
                            ("segments_trainval.csv", "annotations_trainval_sha256")):
        if sha256(source / "inputs" / filename) != freeze[field]:
            raise ValueError(f"Frozen input changed: {source.name}/{filename}")
    manifest = read_manifest(source / "inputs/manifest.csv")
    if manifest_split_hash(manifest) != freeze["split_hash"]:
        raise ValueError("Frozen source split changed.")
    expected = {row["video_id"]: row for row in freeze["sources"]}
    active = [row for row in manifest if row["split"] in {"train", "val"}]
    if {row["video_id"] for row in active} != set(expected):
        raise ValueError("Training/validation source membership changed.")
    for row in active:
        item = expected[row["video_id"]]
        if row["split"] != item["split"] or row["keypoints_path"] != item["keypoints_path"]:
            raise ValueError(f"Motion identity changed: {row['video_id']}")
        if sha256(resolve_path(row["keypoints_path"])) != item["keypoints_sha256"]:
            raise ValueError(f"Motion bytes changed: {row['video_id']}")
    allowed = {row["video_id"] for row in active}
    annotations = read_annotations(source / "inputs/segments_trainval.csv")
    if any(row["video_id"] not in allowed for row in annotations):
        raise ValueError("Working annotations include held-out or unknown videos.")
    metadata = json.loads((source / "dataset/metadata.json").read_text(encoding="utf-8"))
    if metadata["annotations_sha256"] != sha256(source / "inputs/segments_trainval.csv"):
        raise ValueError("Dataset annotations differ from the frozen inputs.")
    if metadata["preprocessing"] != plan["preprocessing"] or metadata["test_included"]:
        raise ValueError("Preprocessing changed or dataset includes test arrays.")
    check = json.loads((source / "dataset_check.json").read_text(encoding="utf-8"))
    fingerprint = read_fingerprint(source / "dataset/array_fingerprint.json", check["array_fingerprint_sha256"])
    if fingerprint["source_dataset_sha256"] != check["dataset_sha256"]:
        raise ValueError("Array fingerprint describes a different original dataset.")
    return plan, manifest, annotations


def copy_inputs(source, output):
    output.mkdir(parents=True, exist_ok=True)
    for relative in ("experiment_plan.json", "inputs/input_freeze.json", "inputs/manifest.csv",
                     "inputs/segments_trainval.csv", "dataset_check.json", "dataset/array_fingerprint.json"):
        src, dst = source / relative, output / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and sha256(dst) != sha256(src):
            raise ValueError(f"Existing output contains different inputs: {dst}")
        if not dst.exists():
            shutil.copy2(src, dst)


def evaluate_validation(output, plan, manifest, annotations):
    torch.set_num_threads(int(plan["training"]["num_threads"]))
    torch.use_deterministic_algorithms(True)
    settings = plan["search_settings"]
    records = []
    for seed in plan["seeds"]:
        checkpoint = output / "runs" / f"seed_{seed}" / "best.pt"
        target = checkpoint.parent / "validation"
        if (target / "duration_metrics.json").exists():
            raise FileExistsError(f"Validation output already exists: {target}; choose a new output directory.")
        events, durations = [], []
        for source in manifest:
            if source["split"] != "val":
                continue
            video = source["video_id"]
            prediction = predict_video(checkpoint, resolve_path(source["keypoints_path"]),
                video_path=source["video_path"], video_id=video, device="cpu", **settings)
            validate_prediction_split(prediction, manifest_split_hash(manifest))
            save_result(prediction, target / "predictions" / f"{video}.json")
            labels = [row for row in annotations if row["video_id"] == video]
            events.append(evaluate_prediction(prediction, labels, iou_threshold=.5,
                window_label_purity=.8, allow_partial_annotations=True))
            durations.append(duration_classification_metrics(prediction, labels))
        event_summary, duration_summary = aggregate_evaluations(events), aggregate_duration_metrics(durations)
        write_json(target / "window_and_event_metrics.json", event_summary)
        write_json(target / "duration_metrics.json", duration_summary)
        write_json(target / "per_video_events.json", events)
        records.append({"experiment": plan["experiment"], "seed": seed,
            "duration_macro_f1": duration_summary["macro_f1"], "duration_accuracy": duration_summary["accuracy"],
            "duration_coverage": duration_summary["coverage"], "scored_duration_sec": duration_summary["scored_duration_sec"],
            "annotation_time_sha256": duration_summary["annotation_time_sha256"],
            "event_f1": event_summary["events"]["overall"]["f1"], "event_macro_f1": event_summary["events"]["macro_f1"],
            "kick_duration": duration_summary["per_class"]["kick"],
            "kick_events": event_summary["events"]["per_class"]["kick"],
            "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)})
        print(f"{output.name}: validation seed {seed}, Macro-F1={duration_summary['macro_f1']:.6f}", flush=True)
    summary = group_summary(plan["experiment"], records)
    summary.update(evaluation_role="validation_reproduction", test_sources_opened=False,
                   prior_test_already_inspected_during_original_development=True)
    for metric in ("precision", "recall", "f1"):
        for key in ("kick_duration", "kick_events"):
            values = np.asarray([row[key][metric] for row in records], dtype=float)
            summary[f"{key}_{metric}_mean"] = float(values.mean())
            summary[f"{key}_{metric}_std"] = float(values.std())
    representative = choose_by_metrics(records, "duration_macro_f1", "event_f1")
    summary["representative_seed"] = representative["seed"]
    write_json(output / "validation_comparison.json", summary)
    return summary


def run(source_root, output_root, names, stage):
    source_root, output_root = Path(source_root).resolve(), Path(output_root).resolve()
    if source_root == output_root or source_root in output_root.parents or output_root in source_root.parents:
        raise ValueError("Output must be outside the frozen source directory.")
    results = []
    for name in names:
        source, output = source_root / name, output_root / name
        plan, manifest, annotations = verify_source(source)
        record = {"experiment": name, "input_hashes_verified": True, "test_sources_opened": False}
        if stage == "verify":
            results.append(record)
            continue
        copy_inputs(source, output)
        if stage in {"build", "all"}:
            if (output / "dataset/dataset.npz").exists():
                raise FileExistsError(f"Dataset already exists: {output}; choose a new output directory.")
            dataset, metadata = build_dataset(output / "inputs/manifest.csv", output / "inputs/segments_trainval.csv",
                output / "dataset", plan["preprocessing"], include_test=False)
            record["dataset_reproduction"] = verify_arrays(source / "dataset/array_fingerprint.json", dataset)
            record["counts"] = metadata["counts"]
            write_json(output / "dataset_reproduction_check.json", record)
        if stage in {"train", "all"}:
            verify_arrays(source / "dataset/array_fingerprint.json", output / "dataset/dataset.npz")
            if (output / "runs").exists():
                raise FileExistsError(f"Run directory already exists: {output / 'runs'}; choose a new output directory.")
            print(f"Reproducing {name}: seeds {plan['seeds']}, epochs {plan['training']['epochs']}", flush=True)
            train_experiment(output / "dataset/dataset.npz", output / "runs", copy.deepcopy(plan["training"]))
        if stage in {"validate", "all"}:
            reproduced = evaluate_validation(output, plan, manifest, annotations)
            original = json.loads((source / "validation_comparison.json").read_text(encoding="utf-8"))
            comparisons = {}
            for key in ("duration_macro_f1_mean", "duration_accuracy_mean", "duration_coverage_mean", "event_f1_mean"):
                comparisons[key] = {"recorded": original[key], "reproduced": reproduced[key],
                    "absolute_difference": abs(original[key] - reproduced[key]),
                    "matches_within_1e_10": bool(np.isclose(original[key], reproduced[key], rtol=0, atol=1e-10))}
            original_selection = json.loads((source / "selection_freeze.json").read_text(encoding="utf-8"))
            record["comparison"] = comparisons
            record["representative_seed_matches"] = original_selection["representative_seed"] == reproduced["representative_seed"]
            record["reproduction_changes_submitted_model"] = False
            write_json(output / "reproduction_check.json", record)
        results.append(record)
    if stage != "verify":
        write_json(output_root / "reproduction_summary.json", {"stage": stage, "experiments": results,
                   "test_sources_opened": False, "submitted_model_unchanged": True})
    print(json.dumps({"stage": stage, "experiments": results, "output": str(output_root),
                      "test_sources_opened": False}, ensure_ascii=False, indent=2), flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["verify", "build", "train", "validate", "all"], default="verify")
    parser.add_argument("--experiments", nargs="+", choices=["R1", "R2", "R3"], default=["R1", "R2", "R3"])
    parser.add_argument("--source", type=Path, default=ROOT / "experiments/revision")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/revision_reproduction")
    args = parser.parse_args(argv)
    if len(set(args.experiments)) != len(args.experiments):
        parser.error("Each experiment may be listed only once.")
    run(args.source, args.output, args.experiments, args.stage)


if __name__ == "__main__":
    main()
