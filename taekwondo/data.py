"""Shared sequence construction for the course p2 dataset and p4 search stages."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .preprocessing import load_motion, resample_motion, resolve_config, runs, window_features

LABELS = ["block", "kick", "punch", "background"]
DISPLAY_LABELS = ["막기", "차기", "지르기", "기타"]
ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value, root=ROOT):
    if not value or not str(value).strip():
        raise ValueError("An executable manifest path is empty")
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def read_manifest(path, require_files=False, root=ROOT):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Manifest is empty")
    required = {"video_id", "original_source_id", "performer_id", "split", "video_path", "keypoints_path"}
    if not required.issubset(rows[0]):
        raise ValueError(f"Missing manifest columns: {sorted(required - set(rows[0]))}")
    ids = [r["video_id"] for r in rows]
    if any(not v.strip() for v in ids) or len(set(ids)) != len(ids):
        raise ValueError("video_id must be nonempty and unique")
    if any(r["split"] not in {"train", "val", "test"} for r in rows):
        raise ValueError("Every split must be train, val, or test")
    groups = defaultdict(set)
    for row in rows:
        if not row["original_source_id"].strip():
            raise ValueError(f"Missing original_source_id: {row['video_id']}")
        groups[("source", row["original_source_id"])].add(row["split"])
        person = row["performer_id"].strip()
        if person and person.lower() not in {"unknown", "unverified", "n/a"}:
            # A semicolon-separated list supports clips with multiple known performers.
            for identifier in person.split(";"):
                groups[("performer", identifier.strip())].add(row["split"])
        if require_files and not resolve_path(row["keypoints_path"], root).is_file():
            raise FileNotFoundError(row["keypoints_path"])
    overlap = {str(k): sorted(v) for k, v in groups.items() if len(v) > 1}
    if overlap:
        raise ValueError(f"Source/performer leakage across splits: {overlap}")
    return rows


def read_annotations(path, video_ids=None):
    grouped = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        video = row["video_id"]
        if video_ids is not None and video not in video_ids:
            raise ValueError(f"Annotation refers to unknown video: {video}")
        if row.get("status") not in {"confirmed", "uncertain"}:
            raise ValueError("Annotation status must be confirmed or uncertain")
        start, end = float(row["start_sec"]), float(row["end_sec"])
        if not np.isfinite([start, end]).all() or start < 0 or end <= start:
            raise ValueError(f"Invalid annotation interval: {row}")
        if row["label"] not in LABELS:
            raise ValueError(f"Unsupported annotation label: {row['label']}")
        grouped[video].append({"start_sec": start, "end_sec": end, "label": row["label"],
                               "status": row["status"], "notes": row.get("notes", "")})
    for video, intervals in grouped.items():
        intervals.sort(key=lambda r: r["start_sec"])
        for first, second in zip(intervals[:-1], intervals[1:]):
            if second["start_sec"] < first["end_sec"] - 1e-8:
                raise ValueError(f"Overlapping reviewed annotations in {video}: {first}, {second}")
        grouped[video] = [row for row in intervals if row["status"] == "confirmed"]
    return grouped


def make_windows(npz_path, config=None):
    cfg = resolve_config(config)
    raw = load_motion(npz_path)
    sampled = resample_motion(raw, cfg)
    p, times, shots = sampled["positions"], sampled["timestamps"], sampled["shot_ids"]
    length, stride, fps = cfg["window_frames"], cfg["stride_frames"], cfg["target_fps"]
    features = 198 if cfg["feature_mode"] == "normalized_velocity" else 99
    xs, starts, ends, qualities, valid, reasons = [], [], [], [], [], []
    for start in range(0, max(0, len(p) - length + 1), stride):
        stop = start + length
        window = p[start:stop]
        core_valid = np.isfinite(window[:, cfg["required_joints"]]).all(axis=2)
        anchors_valid = np.isfinite(window[:, cfg["anchor_joints"]]).all(axis=(1, 2))
        frame_valid = (core_valid.mean(axis=1) + 1e-9 >= cfg["min_core_joint_fraction"]) & anchors_valid
        quality = float(frame_valid.mean())
        too_long_gap = any((hi - lo) / fps > cfg["max_gap_sec"] + 1e-9 for lo, hi in runs(~frame_valid))
        same_shot = bool(shots[start] >= 0 and np.all(shots[start:stop] == shots[start]))
        x, normalizable = window_features(window, cfg)
        reason = ""
        if not same_shot:
            reason = "cut_or_time_gap"
        elif quality + 1e-9 < cfg["min_valid_ratio"] or too_long_gap:
            reason = "insufficient_pose"
        elif not normalizable:
            reason = "invalid_body_scale"
        xs.append(x)
        starts.append(float(times[start]))
        ends.append(float(times[start] + length / fps))
        qualities.append(quality)
        valid.append(not reason)
        reasons.append(reason)
    return {"X": np.stack(xs).astype(np.float32) if xs else np.empty((0, length, features), np.float32),
            "start_sec": np.asarray(starts, np.float64), "end_sec": np.asarray(ends, np.float64),
            "quality": np.asarray(qualities, np.float32), "valid": np.asarray(valid, bool),
            "rejection_reason": np.asarray(reasons, dtype=str), "config": cfg,
            "duration_sec": sampled["source_end_sec"], "source_start_sec": sampled["source_start_sec"],
            "repaired_joint_samples": sampled["repaired_joint_samples"]}


def interval_label(start, end, annotations, purity):
    center = (start + end) / 2
    central = [r for r in annotations if r["start_sec"] <= center < r["end_sec"]]
    if len(central) != 1:
        return None, "unannotated_center"
    label = central[0]["label"]
    overlap = sum(max(0.0, min(end, r["end_sec"]) - max(start, r["start_sec"]))
                  for r in annotations if r["label"] == label)
    if overlap / (end - start) + 1e-9 < purity:
        return None, "ambiguous_label_boundary"
    return LABELS.index(label), ""


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_split_hash(rows):
    signature = sorted((r["video_id"], r["original_source_id"], r["performer_id"], r["split"]) for r in rows)
    return hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest()


def build_dataset(manifest_path, annotations_path, output, config=None, include_test=False, root=ROOT):
    cfg = resolve_config(config)
    rows = read_manifest(manifest_path)
    labels = read_annotations(annotations_path, {row["video_id"] for row in rows})
    parts = ["train", "val"] + (["test"] if include_test else [])
    contents = {part: defaultdict(list) for part in parts}
    rejection_counts, sources = Counter(), []
    for row in rows:
        if row["split"] not in parts:
            continue
        path = resolve_path(row["keypoints_path"], root)
        windows = make_windows(path, cfg)
        counts, rejected = Counter(), Counter()
        for i, (start, end) in enumerate(zip(windows["start_sec"], windows["end_sec"])):
            if not windows["valid"][i]:
                rejected[str(windows["rejection_reason"][i])] += 1
                continue
            label, reason = interval_label(start, end, labels[row["video_id"]], cfg["label_purity"])
            if label is None:
                rejected[reason] += 1
                continue
            target = contents[row["split"]]
            for key, value in (("X", windows["X"][i]), ("y", label), ("video_ids", row["video_id"]),
                               ("start_sec", start), ("end_sec", end), ("quality", windows["quality"][i])):
                target[key].append(value)
            counts[LABELS[label]] += 1
        rejection_counts.update(rejected)
        sources.append({"video_id": row["video_id"], "split": row["split"],
                        "original_source_id": row["original_source_id"], "performer_id": row["performer_id"],
                        "keypoints_path": row["keypoints_path"], "keypoints_sha256": _sha256(path),
                        "windows": len(windows["X"]), "counts": dict(counts), "rejections": dict(rejected)})
    arrays, counts = {}, {}
    feature_count = 198 if cfg["feature_mode"] == "normalized_velocity" else 99
    for part in parts:
        values = contents[part]
        arrays[f"X_{part}"] = np.stack(values["X"]).astype(np.float32) if values["X"] else np.empty((0, cfg["window_frames"], feature_count), np.float32)
        for key, dtype in (("y", np.int64), ("video_ids", str), ("start_sec", np.float64), ("end_sec", np.float64), ("quality", np.float32)):
            arrays[f"{key}_{part}"] = np.asarray(values[key], dtype=dtype)
        counts[part] = {"windows": len(values["y"]), "per_class": {name: values["y"].count(i) for i, name in enumerate(LABELS)},
                        "source_videos": len({v for v in values["video_ids"]})}
    metadata = {"schema_version": 1, "preprocessing": cfg, "labels": LABELS,
                "split_hash": manifest_split_hash(rows),
                "manifest_sha256": _sha256(manifest_path), "annotations_sha256": _sha256(annotations_path),
                "manifest_path": str(manifest_path), "annotations_path": str(annotations_path),
                "counts": counts, "rejections": dict(rejection_counts), "sources": sources,
                "test_included": bool(include_test), "annotation_rule": "confirmed center label and minimum full-window time coverage",
                "quality_rule": "fraction of frames meeting min_core_joint_fraction of finite required joints AND all anchor_joints finite after bounded repair; long invalid-frame gaps and cuts rejected",
                "missing_joint_values": "zero-filled after feature computation; no time compression; missing joints and true zero coordinates are not distinguishable without explicit mask features",
                "unknown_performers": [r["video_id"] for r in rows if r["performer_id"].lower().strip() in {"", "unknown", "unverified", "n/a"}]}
    output = Path(output)
    if output.suffix != ".npz":
        output = output / "dataset.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    output.with_name("metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return output, metadata
