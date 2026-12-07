"""Run predeclared train/validation conditions after verifying frozen input hashes."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path

from taekwondo.data import read_manifest, resolve_path, manifest_split_hash
from taekwondo.training import train_experiment
from scripts.array_fingerprint import read_fingerprint


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs(root):
    root = Path(root).resolve()
    plan = json.loads((root / "experiment_plan.json").read_text())
    freeze_path = root / "inputs/input_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("status") != "frozen_before_final_training":
        raise ValueError("Inputs have not been frozen for final training")
    if sha256(freeze_path) != plan["input_freeze_sha256"]:
        raise ValueError("Frozen input record changed")
    manifest_path = root / "inputs/manifest.csv"
    if sha256(manifest_path) != freeze["manifest_sha256"]:
        raise ValueError("Manifest changed after freezing")
    manifest = read_manifest(manifest_path)
    if manifest_split_hash(manifest) != freeze["split_hash"] or freeze["split_hash"] != plan["split_hash"]:
        raise ValueError("Source split changed")
    expected = {r["video_id"]: r for r in freeze["sources"] if r["split"] in {"train", "val"}}
    active = [r for r in manifest if r["split"] in {"train", "val"}]
    if {r["video_id"] for r in active} != set(expected):
        raise ValueError("Frozen training/validation source membership changed")
    for row in active:
        if sha256(resolve_path(row["keypoints_path"])) != expected[row["video_id"]]["keypoints_sha256"]:
            raise ValueError(f"Keypoints changed: {row['video_id']}")
    annotation_hash = sha256(root / "inputs/segments_trainval.csv")
    dataset_qc = json.loads((root / "dataset_qc.json").read_text(encoding="utf-8"))
    for experiment in plan["experiments"]:
        metadata = json.loads((root / "datasets" / experiment["name"] / "metadata.json").read_text())
        if metadata["annotations_sha256"] != annotation_hash or metadata["split_hash"] != freeze["split_hash"]:
            raise ValueError("Built dataset does not match frozen annotation/split inputs")
        if metadata["preprocessing"] != experiment["preprocessing"] or metadata["test_included"]:
            raise ValueError("Dataset preprocessing changed or contains test arrays")
        if any(n == 0 for split in ("train", "val") for n in metadata["counts"][split]["per_class"].values()):
            raise ValueError(f"{experiment['name']} has an empty train/validation class")
        read_fingerprint(root / "datasets" / experiment["name"] / "array_fingerprint.json",
                         dataset_qc["experiments"][experiment["name"]]["array_fingerprint_sha256"])
    return plan, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    root = args.experiment_root.resolve()
    plan, _ = verify_inputs(root)
    if args.check_only:
        print("Verified frozen train/validation hashes; test keypoints were not opened.")
        return
    (root / "logs").mkdir(exist_ok=True)
    for experiment in plan["experiments"]:
        name, config = experiment["name"], experiment["training"]
        output = root / "runs" / name
        dataset = root / "datasets" / name / "dataset.npz"
        if (output / "status.json").exists():
            status = json.loads((output / "status.json").read_text())
            recorded = json.loads((output / "config.json").read_text())
            if status["status"] == "completed" and status["dataset_sha256"] == sha256(dataset) and recorded == config:
                print(f"Already completed: {name}", flush=True)
                continue
            raise ValueError(f"Incomplete or mismatched existing run: {output}")
        print(f"Training {name}, seeds={config['seeds']}", flush=True)
        with (root / "logs" / f"{name}_training.log").open("w", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log):
                train_experiment(dataset, output, config)
        print(f"Completed {name}; test remains locked", flush=True)


if __name__ == "__main__":
    main()
