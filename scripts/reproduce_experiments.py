"""Reproduce bundled experiments in a NEW directory; preserve submitted histories."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

import numpy as np

from scripts.run_frozen_training import sha256, verify_inputs
from scripts.array_fingerprint import verify_arrays
from taekwondo.data import ROOT, build_dataset, read_manifest, resolve_path, manifest_split_hash
from taekwondo.training import train_experiment
from taekwondo.predict import predict_video, merge_segments, save_result
from taekwondo.evaluation import (read_annotations, evaluate_prediction, aggregate_evaluations,
                                  validate_prediction_split, write_json)


def _same_arrays(original_path, rebuilt_path):
    with np.load(original_path, allow_pickle=False) as original, np.load(rebuilt_path, allow_pickle=False) as rebuilt:
        if set(original.files) != set(rebuilt.files):
            raise ValueError("Rebuilt dataset has different array names")
        for key in original.files:
            left, right = original[key], rebuilt[key]
            if left.shape != right.shape or left.dtype != right.dtype:
                raise ValueError(f"Rebuilt dataset has a different shape or dtype: {key}")
            matches = np.allclose(left, right, rtol=1e-6, atol=1e-7) if left.dtype.kind == "f" else np.array_equal(left, right)
            if not matches:
                raise ValueError(f"Rebuilt dataset differs from the submitted arrays: {key}")
    return {"all_arrays_match": True, "float_rtol": 1e-6, "float_atol": 1e-7}


def _new_output(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Reproduction output must be separate from the bundled experiment directory")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _copy_unchanged(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha256(destination) != sha256(source):
        raise ValueError(f"Existing reproduction input differs: {destination}; choose a new output directory")
    if not destination.exists():
        shutil.copy2(source, destination)


def final_experiments(source, output, stage):
    source = Path(source).resolve()
    plan, _ = verify_inputs(source)
    if stage == "verify":
        return {"status": "verified", "phase": "final", "test_data_opened": False}
    output = _new_output(source, output)
    for name in ("experiment_plan.json", "dataset_qc.json", "inputs/manifest.csv", "inputs/segments_trainval.csv", "inputs/input_freeze.json"):
        _copy_unchanged(source / name, output / name)
    for experiment in plan["experiments"]:
        relative = Path("datasets") / experiment["name"] / "array_fingerprint.json"
        _copy_unchanged(source / relative, output / relative)
    if stage == "test":
        from scripts.evaluate_frozen_test import run as evaluate_test
        selection = json.loads((source / "selection_freeze.json").read_text(encoding="utf-8"))
        for name in ("selection_freeze.json", "test_protocol.json"):
            _copy_unchanged(source / name, output / name)
        for experiment in plan["experiments"]:
            for filename in ("metadata.json",):
                relative = Path("datasets") / experiment["name"] / filename
                _copy_unchanged(source / relative, output / relative)
        for name in dict.fromkeys([plan["experiments"][0]["name"], selection["selected_experiment"]]):
            for seed in plan["seeds"]:
                relative = Path("runs") / name / f"seed_{seed}" / "best.pt"
                _copy_unchanged(source / relative, output / relative)
        _copy_unchanged(source / "test_annotation_reference.json", output / "test_annotation_reference.json")
        evaluate_test(output, ROOT / "data/annotations/segments.csv")
        return {"status": "completed", "phase": "final", "stage": "test", "output": str(output),
                "submitted_checkpoints_reused": True, "model_selection_changed": False, "test_evaluated": True}
    if stage in {"build", "all"}:
        checks = {}
        for experiment in plan["experiments"]:
            name = experiment["name"]
            dataset, metadata = build_dataset(output / "inputs/manifest.csv", output / "inputs/segments_trainval.csv",
                output / "datasets" / name, experiment["preprocessing"], include_test=False)
            checks[name] = verify_arrays(source / "datasets" / name / "array_fingerprint.json", dataset)
            checks[name]["counts"] = metadata["counts"]
        write_json(output / "dataset_reproduction_check.json", {"phase": "final", "checks": checks, "test_data_opened": False})
    if stage in {"train", "validate", "all"}:
        verify_inputs(output)
    if stage in {"train", "all"}:
        for experiment in plan["experiments"]:
            name = experiment["name"]
            verify_arrays(source / "datasets" / name / "array_fingerprint.json",
                          output / "datasets" / name / "dataset.npz")
            run = output / "runs" / name
            if run.exists():
                raise FileExistsError(f"Reproduction run already exists: {run}; use --stage validate or a new output directory")
            train_experiment(output / "datasets" / name / "dataset.npz", run, experiment["training"])
    if stage in {"validate", "all"}:
        from scripts.validate_frozen_experiments import run as validate
        selection = validate(output)
        original_selection = json.loads((source / "selection_freeze.json").read_text(encoding="utf-8"))
        comparison = {key: {"submitted": original_selection[key], "reproduced": selection[key],
                             "matches": original_selection[key] == selection[key]}
                      for key in ("selected_experiment", "selected_min_duration_sec", "representative_seed")}
        write_json(output / "selection_reproduction_check.json", {"comparison": comparison,
            "note": "Reproduction never replaces the submitted model; numerical differences depend on the installed environment.",
            "test_data_opened": False})
    return {"status": "completed", "phase": "final", "stage": stage, "output": str(output), "test_data_opened": False}


def _pilot_source(source):
    source = Path(source).resolve()
    runs = source / "runs"
    manifest = runs / "frozen_inputs/manifest.csv"
    annotations = runs / "frozen_inputs/segments_trainval.csv"
    rows = read_manifest(manifest)
    split_hash = manifest_split_hash(rows)
    allowed = {row["video_id"] for row in rows if row["split"] in {"train", "val"}}
    if any(row["video_id"] not in allowed for row in read_annotations(annotations)):
        raise ValueError("Pilot reproduction annotations include held-out data")
    registry = json.loads((runs / "experiment_registry.json").read_text(encoding="utf-8"))
    historical_annotations = {sha256(path): path for path in (annotations, source / "segments.csv") if path.is_file()}
    for experiment in registry:
        if experiment.get("experiment_type") == "search_postprocessing_only":
            continue
        metadata = json.loads((runs / experiment["run_name"] / "dataset_metadata.json").read_text(encoding="utf-8"))
        if metadata["split_hash"] != split_hash or metadata["annotations_sha256"] not in historical_annotations:
            raise ValueError("Pilot frozen split or annotations differ from the recorded training inputs")
        experiment["reproduction_annotation_source"] = str(historical_annotations[metadata["annotations_sha256"]])
        for item in metadata.get("sources", []):
            if item["split"] not in {"train", "val"}:
                continue
            row = next(row for row in rows if row["video_id"] == item["video_id"])
            if sha256(resolve_path(row["keypoints_path"])) != item["keypoints_sha256"]:
                raise ValueError(f"Pilot keypoint provenance differs: {row['video_id']}")
    return registry, rows, manifest, annotations, split_hash


def pilot_experiments(source, output, stage):
    source = Path(source).resolve()
    registry, rows, manifest, annotations, split_hash = _pilot_source(source)
    if stage == "verify":
        return {"status": "verified", "phase": "pilot", "test_data_opened": False}
    output = _new_output(source, output)
    original_runs = source / "runs"
    _copy_unchanged(manifest, output / "inputs/manifest.csv")
    _copy_unchanged(annotations, output / "inputs/segments_trainval.csv")
    _copy_unchanged(source / "segments.csv", output / "inputs/segments_original_all.csv")
    manifest, annotations = output / "inputs/manifest.csv", output / "inputs/segments_trainval.csv"
    for experiment in registry:
        if experiment.get("experiment_type") == "search_postprocessing_only":
            continue
        name, recorded = experiment["experiment"], original_runs / experiment["run_name"]
        metadata = json.loads((recorded / "dataset_metadata.json").read_text(encoding="utf-8"))
        config = json.loads((recorded / "config.json").read_text(encoding="utf-8"))
        dataset, run = output / "datasets" / name / "dataset.npz", output / "runs" / name
        if stage in {"build", "all"}:
            experiment_annotations = (annotations if metadata["annotations_sha256"] == sha256(annotations)
                                      else output / "inputs/segments_original_all.csv")
            _, rebuilt = build_dataset(manifest, experiment_annotations, dataset, metadata["preprocessing"], include_test=False)
            if rebuilt["counts"] != metadata["counts"]:
                raise ValueError(f"Pilot rebuilt counts differ: {name}")
        if stage in {"train", "all"}:
            if run.exists():
                raise FileExistsError(f"Pilot reproduction run exists: {run}; choose a new output directory")
            train_experiment(dataset, run, config)
    if stage in {"validate", "all"}:
        truth = read_annotations(annotations)
        for experiment in registry:
            name = experiment["experiment"]
            replay = experiment.get("experiment_type") == "search_postprocessing_only"
            checkpoint = output / "runs" / ("E6" if replay else name) / "seed_42/best.pt"
            target = output / "evaluation" / name
            results = []
            for row in rows:
                if row["split"] != "val":
                    continue
                identity = row["video_id"]
                if replay:
                    original = json.loads((output / "evaluation/E6/predictions" / f"{identity}.json").read_text())
                    prediction = copy.deepcopy(original)
                    prediction["segments"] = merge_segments(prediction["timeline"], min_duration_sec=.75, merge_gap_sec=0.)
                    prediction["metadata"]["search_settings"]["min_duration_sec"] = .75
                else:
                    prediction = predict_video(checkpoint, resolve_path(row["keypoints_path"]), video_path=row["video_path"],
                                               video_id=identity, device="cpu", confidence=.5, min_duration_sec=.2, merge_gap_sec=0.)
                validate_prediction_split(prediction, split_hash)
                save_result(prediction, target / "predictions" / f"{identity}.json")
                results.append(evaluate_prediction(prediction, [r for r in truth if r["video_id"] == identity],
                    iou_threshold=.5, window_label_purity=.8, allow_partial_annotations=True))
            write_json(target / "summary.json", aggregate_evaluations(results))
    return {"status": "completed", "phase": "pilot", "stage": stage, "output": str(output), "test_data_opened": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["final", "pilot"], default="final")
    parser.add_argument("--stage", choices=["verify", "build", "train", "validate", "all", "test"], default="verify")
    parser.add_argument("--allow-test", action="store_true", help="Explicitly reproduce frozen final-test results; no tuning")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.stage == "test" and (args.phase != "final" or not args.allow_test):
        parser.error("The test stage requires --phase final --allow-test")
    source = args.source or ROOT / "experiments" / args.phase
    output = args.output or ROOT / "runs" / ("reproduction_test" if args.stage == "test" else "reproduction_" + args.phase)
    function = final_experiments if args.phase == "final" else pilot_experiments
    print(json.dumps(function(source, output, args.stage), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
