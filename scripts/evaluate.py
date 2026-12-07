"""Evaluate frozen predictions against independent, manually confirmed intervals."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from taekwondo.data import read_manifest
from taekwondo.evaluation import (
    LABELS, aggregate_evaluations, evaluate_prediction, plot_confusion_matrix,
    read_annotations, write_csv, write_json, manifest_split_hash, validate_prediction_split,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", nargs="+", required=True, help="p4 JSON paths or quoted glob patterns")
    parser.add_argument("--annotations", default="data/annotations/segments.csv")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--allow-test", action="store_true", help="Explicit final test evaluation after model/settings are frozen")
    parser.add_argument("--allow-partial-annotations", action="store_true")
    parser.add_argument("--iou-threshold", type=float, default=.5)
    parser.add_argument("--window-label-purity", type=float, default=.8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        parser.error("Final test evaluation requires --allow-test after model and search settings are frozen")
    manifest_rows = read_manifest(args.manifest, require_files=False)
    manifest = {row["video_id"]: row for row in manifest_rows}
    frozen_split_hash = manifest_split_hash(manifest_rows)
    annotations = read_annotations(args.annotations)
    paths = []
    for pattern in args.predictions:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No prediction file matches {pattern}")
        paths.extend(Path(path) for path in matches)
    if len(set(path.resolve() for path in paths)) != len(paths):
        raise ValueError("Repeated prediction paths")
    results = []
    source_ids = []
    for path in paths:
        prediction = json.loads(path.read_text(encoding="utf-8"))
        validate_prediction_split(prediction, frozen_split_hash)
        video_id = prediction["video_id"]
        if video_id not in manifest or manifest[video_id]["split"] != args.split:
            raise ValueError(f"Prediction {video_id} is not in the requested {args.split} manifest split")
        source_id = manifest[video_id].get("original_source_id", "").strip()
        if not source_id:
            raise ValueError(f"Missing original source identity for {video_id}")
        source_ids.append(source_id)
        result = evaluate_prediction(
            prediction, [r for r in annotations if r["video_id"] == video_id],
            iou_threshold=args.iou_threshold, window_label_purity=args.window_label_purity,
            allow_partial_annotations=args.allow_partial_annotations,
        )
        result["prediction_path"] = str(path)
        result["prediction_metadata"] = prediction.get("metadata", {})
        results.append(result)
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Repeated original source in evaluation; do not count multiple clips as independent videos")
    summary = aggregate_evaluations(results)
    summary["split"] = args.split
    summary["split_hash"] = frozen_split_hash
    summary["original_source_ids"] = source_ids
    summary["protocol"] = {
        "classification": "Raw classifier argmax on valid poses and operating labels with abstentions are reported separately.",
        "event_matching": "Class-aware maximum-cardinality then IoU one-to-one matching.",
        "partial_annotations_allowed": args.allow_partial_annotations,
        "window_label_purity": args.window_label_purity,
        "iou_threshold": args.iou_threshold,
        "final_test_explicitly_enabled": args.allow_test,
        "checkpoint_split_hash_verified": True,
    }
    output = Path(args.output)
    write_json(output / "summary.json", summary)
    write_json(output / "per_video.json", results)
    write_csv(output / "window_predictions.csv", [row for r in results for row in r["window_predictions"]])
    write_csv(output / "per_video.csv", summary["per_video"])
    write_csv(output / "event_metrics.csv", [{"label": label, **metrics} for label, metrics in summary["events"]["per_class"].items()])
    for key in ["model_on_valid_windows", "model_with_pose_abstentions", "operating_with_abstentions"]:
        metrics = summary[key]
        write_csv(output / f"{key}_class_metrics.csv", [
            {"label": label, **metrics["classification_report"][label]} for label in LABELS
        ])
        plot_confusion_matrix(metrics["confusion_matrix"], LABELS, output / f"{key}_confusion.png",
                              column_labels=metrics["confusion_columns"], title=key.replace("_", " ").capitalize())
    print(json.dumps({"split": args.split, "original_videos": summary["n_original_videos"],
                      "model_macro_f1": summary["model_on_valid_windows"]["macro_f1"],
                      "operating_accuracy": summary["operating_with_abstentions"]["accuracy"],
                      "event_f1": summary["events"]["overall"]["f1"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
