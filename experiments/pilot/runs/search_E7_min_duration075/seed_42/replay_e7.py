"""Replay the single approved E7 search setting on saved E6 validation predictions.

Run from the project root with:
  PYTHONPATH=../analysis/pilot/runs/search_E7_min_duration075/seed_42 python -m replay_e7
No checkpoint, video, keypoint file, or test prediction is opened.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def scored_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    run = Path(__file__).resolve().parent
    runs = run.parent.parent
    project = runs.parents[2] / "taekwondo_action_search"
    source = runs / "mlp_v03_balanced_normalized_core10/seed_42/evaluation_val"
    output = run / "evaluation_val"
    predictions = output / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    manifest = runs / "frozen_inputs/manifest.csv"
    sys.path.insert(0, str(project))
    from taekwondo.predict import merge_segments, save_result

    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        val = [row for row in csv.DictReader(stream) if row["split"] == "val"]
    val_ids = {row["video_id"] for row in val}
    assert len(val_ids) == 5
    annotations = source / "annotations_val.csv"
    assert {row["video_id"] for row in scored_rows(annotations)} <= val_ids
    (output / "annotations_val.csv").write_bytes(annotations.read_bytes())
    old_settings = {"confidence": .5, "min_duration_sec": .2, "merge_gap_sec": 0.}
    new_settings = {"confidence": .5, "min_duration_sec": .75, "merge_gap_sec": 0.}
    config = {
        "experiment_id": "E7", "kind": "search_postprocessing", "split": "val",
        "scope": "Pilot validation only; not final performance.",
        "source_training_run": "mlp_v03_balanced_normalized_core10/seed_42",
        "single_change": "min_duration_sec: 0.2 -> 0.75",
        "source_search_settings": old_settings, "replay_search_settings": new_settings,
        "window_label_purity": .8, "iou_threshold": .5, "allow_partial_annotations": True,
        "training_performed": False, "checkpoint_loaded": False, "threshold_sweep_performed": False,
        "test_data_accessed": False, "manifest_path": str(manifest), "manifest_sha256": sha256(manifest),
        "annotations_sha256": sha256(annotations), "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256(__file__), "prediction_sources": [],
    }
    candidates_before, candidates_after = [], []
    for video_id in sorted(val_ids):
        original_path = source / "predictions" / f"{video_id}.json"
        original_hash = sha256(original_path)
        original = json.loads(original_path.read_text(encoding="utf-8"))
        assert original["video_id"] == video_id
        assert original["metadata"]["search_settings"] == old_settings
        replay = copy.deepcopy(original)
        replay["segments"] = merge_segments(replay["timeline"], min_duration_sec=.75, merge_gap_sec=0.)
        replay["metadata"]["search_settings"] = dict(new_settings)
        provenance = {
            "source_prediction_path": str(original_path), "source_prediction_sha256": original_hash,
            "replay_function": "taekwondo.predict.merge_segments", "replay_settings": new_settings,
            "windows_sha256": canonical_sha256(original["windows"]),
            "timeline_sha256": canonical_sha256(original["timeline"]),
        }
        replay["metadata"]["search_replay"] = provenance
        assert replay["windows"] == original["windows"]
        assert replay["timeline"] == original["timeline"]
        assert {key: value for key, value in replay.items() if key not in {"segments", "metadata"}} == {
            key: value for key, value in original.items() if key not in {"segments", "metadata"}
        }
        assert {key: value for key, value in replay["metadata"].items() if key not in {"search_settings", "search_replay"}} == {
            key: value for key, value in original["metadata"].items() if key != "search_settings"
        }
        destination = predictions / f"{video_id}.json"
        save_result(replay, destination)
        assert sha256(original_path) == original_hash
        config["prediction_sources"].append({"video_id": video_id, **provenance,
            "replay_prediction_path": str(destination), "replay_prediction_sha256": sha256(destination),
            "source_segment_count": len(original["segments"]), "replay_segment_count": len(replay["segments"])})
        candidates_before.extend((video_id, float(row["start_sec"]), float(row["end_sec"])) for row in original["windows"])
        candidates_after.extend((video_id, float(row["start_sec"]), float(row["end_sec"])) for row in replay["windows"])
    assert sorted(candidates_before) == sorted(candidates_after)
    assert len(candidates_after) == 313
    write_json(output / "replay_config.json", config)
    command = [sys.executable, "-m", "scripts.evaluate", "--predictions", str(predictions / "*.json"),
        "--annotations", str(output / "annotations_val.csv"), "--manifest", str(manifest),
        "--split", "val", "--allow-partial-annotations", "--window-label-purity", ".8",
        "--iou-threshold", ".5", "--output", str(output / "metrics")]
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    subprocess.run(command, cwd=project, env=environment, check=True)
    previous = json.loads((source / "metrics/summary.json").read_text())
    current = json.loads((output / "metrics/summary.json").read_text())
    old_rows = scored_rows(source / "metrics/window_predictions.csv")
    new_rows = scored_rows(output / "metrics/window_predictions.csv")
    assert old_rows == new_rows
    assert len(new_rows) == 159
    assert sha256(source / "metrics/window_predictions.csv") == sha256(output / "metrics/window_predictions.csv")
    for key in ["model_on_valid_windows", "model_with_pose_abstentions", "operating_with_abstentions"]:
        assert previous[key] == current[key]
    for key in ["n_original_videos", "video_ids", "scored_duration_sec", "split", "split_hash", "original_source_ids", "protocol"]:
        assert previous[key] == current[key]
    proof = json.loads((source / "comparison_integrity.json").read_text())
    proof.update({"run": "search_E7_min_duration075/seed_42", "kind": "search_postprocessing",
        "source_training_run": config["source_training_run"], "search_settings": {
            **new_settings, "window_label_purity": .8, "allow_partial_annotations": True},
        "windows_identical_to_E6": True, "timelines_identical_to_E6": True,
        "all_window_metrics_identical_to_E6": True,
        "window_predictions_csv_sha256": sha256(output / "metrics/window_predictions.csv"),
        "replay_config_sha256": sha256(output / "replay_config.json")})
    assert canonical_sha256(sorted(candidates_after)) == proof["candidate_sha256"]
    scored = sorted((row["video_id"], float(row["start_sec"]), float(row["end_sec"]), row["true_label"]) for row in new_rows)
    assert canonical_sha256(scored) == proof["scored_sha256"]
    write_json(output / "comparison_integrity.json", proof)
    print(json.dumps({"E6_events": previous["events"], "E7_events": current["events"],
        "window_metrics_identical": True, "candidate_count": 313, "scored_count": 159}, indent=2))


if __name__ == "__main__":
    main()
