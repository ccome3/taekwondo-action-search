"""Batched sequence predictions and time-preserving action retrieval."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

LABELS = ["block", "kick", "punch", "background"]


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_timeline(windows: list[dict], duration_sec: float, *, threshold: float = 0.5,
                   cuts: list[float] | None = None) -> list[dict]:
    """Average overlapping predictions on disjoint source-time intervals."""
    if not 0 <= threshold <= 1 or duration_sec < 0:
        raise ValueError("Invalid confidence threshold or duration")
    cuts = sorted(t for t in (cuts or []) if 0 < t < duration_sec)
    edges = {0.0, float(duration_sec), *cuts}
    for window in windows:
        edges.add(max(0.0, min(duration_sec, float(window["start_sec"]))))
        edges.add(max(0.0, min(duration_sec, float(window["end_sec"]))))
    ordered = sorted(edges)
    timeline = []
    starts = np.asarray([w["start_sec"] for w in windows], dtype=float)
    ends = np.asarray([w["end_sec"] for w in windows], dtype=float)
    valid = np.asarray([w.get("valid", True) for w in windows], dtype=bool)
    probs = np.asarray([w["probabilities"] for w in windows], dtype=float).reshape(-1, 4)
    for start, end in zip(ordered[:-1], ordered[1:]):
        if end - start < 1e-8:
            continue
        middle = (start + end) / 2
        active = (starts <= middle) & (ends > middle) & valid
        prediction = probs[active].mean(axis=0) if active.any() else np.zeros(4)
        confidence = float(prediction.max())
        label = LABELS[int(prediction.argmax())] if active.any() and confidence >= threshold else "unknown"
        timeline.append({"start_sec": round(start, 6), "end_sec": round(end, 6),
                         "label": label, "confidence": round(confidence, 6),
                         "probabilities": prediction.round(6).tolist(), "valid": bool(active.any()),
                         "cut_before": any(abs(start - cut) < 1e-6 for cut in cuts)})
    return timeline


def merge_segments(timeline: list[dict], *, min_duration_sec: float = 0.2,
                   merge_gap_sec: float = 0.0) -> list[dict]:
    """Merge adjacent target labels, optionally bridging short background only."""
    if min_duration_sec < 0 or merge_gap_sec < 0:
        raise ValueError("Durations must be nonnegative")
    runs: list[dict] = []
    for cell in timeline:
        duration = float(cell["end_sec"]) - float(cell["start_sec"])
        if duration <= 0:
            continue
        if (runs and not cell.get("cut_before", False)
                and runs[-1]["label"] == cell["label"]
                and abs(runs[-1]["end_sec"] - cell["start_sec"]) < 1e-5):
            run = runs[-1]
            run["end_sec"] = cell["end_sec"]
            run["confidence_sum"] += float(cell["confidence"]) * duration
            run["predicted_duration"] += duration
        else:
            runs.append({"start_sec": cell["start_sec"], "end_sec": cell["end_sec"],
                         "label": cell["label"], "confidence_sum": float(cell["confidence"]) * duration,
                         "predicted_duration": duration, "cut_before": cell.get("cut_before", False)})
    merged: list[dict] = []
    i = 0
    while i < len(runs):
        current = runs[i].copy()
        while (current["label"] in LABELS[:3] and i + 2 < len(runs)
               and runs[i + 1]["label"] == "background"
               and runs[i + 2]["label"] == current["label"]
               and not runs[i + 1]["cut_before"] and not runs[i + 2]["cut_before"]
               and runs[i + 1]["end_sec"] - runs[i + 1]["start_sec"] <= merge_gap_sec + 1e-8):
            following = runs[i + 2]
            current["end_sec"] = following["end_sec"]
            current["confidence_sum"] += following["confidence_sum"]
            current["predicted_duration"] += following["predicted_duration"]
            i += 2
        if current["label"] in LABELS[:3] and current["end_sec"] - current["start_sec"] >= min_duration_sec - 1e-8:
            merged.append({"start_sec": round(float(current["start_sec"]), 6),
                           "end_sec": round(float(current["end_sec"]), 6), "label": current["label"],
                           "confidence": round(current["confidence_sum"] / current["predicted_duration"], 6)})
        i += 1
    return merged


def _source_metadata(npz_path: Path) -> tuple[float, list[float], tuple[float, float]]:
    with np.load(npz_path, allow_pickle=False) as data:
        timestamps = np.asarray(data["timestamps"], dtype=float)
        fps = float(data["fps"]) if "fps" in data else 30.0
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Source FPS must be positive and finite")
        source_start = float(timestamps[0]) if len(timestamps) else 0.0
        source_end = float(timestamps[-1] + 1 / fps) if len(timestamps) else 0.0
        duration = source_end
        if "metadata_json" in data:
            metadata = json.loads(str(data["metadata_json"].item()))
            declared_duration = float(metadata.get("full_video_duration_sec", metadata.get("duration_sec", 0)))
            if not np.isfinite(declared_duration) or declared_duration < 0:
                raise ValueError("Source duration must be nonnegative and finite")
            duration = max(duration, declared_duration)
        cuts = np.asarray(data["cuts"], dtype=bool) if "cuts" in data else np.zeros(len(timestamps), bool)
        if cuts.shape != timestamps.shape:
            raise ValueError("cuts must match source timestamps")
        return duration, timestamps[cuts].tolist(), (source_start, source_end)


def predict_video(checkpoint_path: str | Path, npz_path: str | Path, *,
                  video_path: str | Path = "", video_id: str | None = None,
                  batch_size: int = 256, device: str = "auto", confidence: float = 0.5,
                  min_duration_sec: float = 0.2, merge_gap_sec: float = 0.0) -> dict[str, Any]:
    import torch
    from taekwondo.data import make_windows
    from taekwondo.models import build_model

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be between zero and one")
    checkpoint_path, npz_path = Path(checkpoint_path), Path(npz_path)
    resolved_device = "cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    required = {"state_dict", "model_config", "preprocessing", "labels"}
    if not required <= checkpoint.keys():
        raise ValueError(f"Checkpoint missing fields: {sorted(required - checkpoint.keys())}")
    if checkpoint["labels"] != LABELS:
        raise ValueError(f"Checkpoint label order must be {LABELS}")
    preprocessing = checkpoint["preprocessing"]
    data = make_windows(npz_path, preprocessing)
    features = np.asarray(data["X"], dtype=np.float32)
    valid = np.asarray(data["valid"], dtype=bool)
    if features.shape[0] != valid.size:
        raise ValueError("Window quality mask length mismatch")
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(resolved_device).eval()
    probabilities = np.zeros((len(features), len(LABELS)), dtype=np.float32)
    indices = np.flatnonzero(valid)
    with torch.inference_mode():
        for offset in range(0, len(indices), batch_size):
            batch_indices = indices[offset:offset + batch_size]
            batch = features[batch_indices]
            if not np.isfinite(batch).all():
                raise ValueError("Valid inference windows contain non-finite values")
            probabilities[batch_indices] = torch.softmax(model(torch.from_numpy(batch).to(resolved_device)), dim=1).cpu().numpy()
    windows = []
    for index, (start, end) in enumerate(zip(data["start_sec"], data["end_sec"])):
        score = float(probabilities[index].max())
        label = LABELS[int(probabilities[index].argmax())] if valid[index] and score >= confidence else "unknown"
        reason = "pose_quality" if not valid[index] else "low_confidence" if score < confidence else "accepted"
        windows.append({"start_sec": round(float(start), 6), "end_sec": round(float(end), 6),
                        "label": label, "confidence": round(score, 6),
                        "probabilities": probabilities[index].round(6).astype(float).tolist(),
                        "valid": bool(valid[index]), "reason": reason,
                        "quality": float(np.asarray(data["quality"])[index])})
    duration, cuts, analyzed_range = _source_metadata(npz_path)
    timeline = build_timeline(windows, duration, threshold=confidence, cuts=cuts)
    segments = merge_segments(timeline, min_duration_sec=min_duration_sec, merge_gap_sec=merge_gap_sec)
    return {"schema_version": 1, "video_id": video_id or npz_path.stem,
            "video_path": str(video_path), "duration_sec": round(duration, 6),
            "model_name": checkpoint_path.parent.name + "/" + checkpoint_path.name,
            "labels": LABELS, "windows": windows, "timeline": timeline, "segments": segments,
            "metadata": {"checkpoint_sha256": file_hash(checkpoint_path), "keypoints_sha256": file_hash(npz_path),
                         "keypoints_path": str(npz_path), "preprocessing": preprocessing,
                         "search_settings": {"confidence": confidence, "min_duration_sec": min_duration_sec,
                                             "merge_gap_sec": merge_gap_sec},
                         "selection_metric": checkpoint.get("selection_metric"),
                         "split_hash": checkpoint.get("split_hash"), "device": resolved_device,
                         "seed": checkpoint.get("seed"), "valid_window_count": int(valid.sum()),
                         "total_window_count": len(features), "cuts_sec": cuts,
                         "analyzed_start_sec": analyzed_range[0], "analyzed_end_sec": analyzed_range[1],
                         "probability_note": "Softmax scores are not calibrated probabilities of correctness."}}


def save_result(result: dict, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
