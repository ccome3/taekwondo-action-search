"""Timestamp-preserving repair adapted from Assignment 3's motion_processing.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

DEFAULT_CONFIG = {
    "target_fps": 30.0, "window_frames": 30, "stride_frames": 15,
    "feature_mode": "xyz", "min_visibility": 0.5, "min_valid_ratio": 0.9,
    "max_gap_sec": 0.15, "smoothing": "none", "smoothing_window_sec": 0.17,
    "smoothing_polyorder": 2, "label_purity": 0.8,
    "required_joints": [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28],
    "min_core_joint_fraction": 1.0, "anchor_joints": [11, 12, 23, 24],
}


def resolve_config(config=None):
    result = {**DEFAULT_CONFIG, **(config or {})}
    if result["feature_mode"] not in {"xyz", "normalized", "normalized_velocity"}:
        raise ValueError("feature_mode must be xyz, normalized, or normalized_velocity")
    if result["smoothing"] not in {"none", "savgol"}:
        raise ValueError("smoothing must be none or savgol")
    for key in ("min_visibility", "min_valid_ratio", "label_purity", "min_core_joint_fraction"):
        if not 0 <= result[key] <= 1:
            raise ValueError(f"{key} must be in [0,1]")
    for key in ("target_fps", "window_frames", "stride_frames", "smoothing_window_sec"):
        if result[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("window_frames", "stride_frames", "smoothing_polyorder"):
        if int(result[key]) != result[key]:
            raise ValueError(f"{key} must be an integer")
        result[key] = int(result[key])
    if result["max_gap_sec"] < 0 or result["smoothing_polyorder"] < 0:
        raise ValueError("Gap and polynomial order cannot be negative")
    for key in ("required_joints", "anchor_joints"):
        joints = np.asarray(result[key])
        if (joints.ndim != 1 or len(joints) == 0 or not np.issubdtype(joints.dtype, np.integer)
                or not np.isin(joints, np.arange(33)).all() or len(np.unique(joints)) != len(joints)):
            raise ValueError(f"{key} must contain unique integer MediaPipe joint indices")
    return result


def runs(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def shot_ranges(cuts):
    n = len(cuts)
    if not n:
        return []
    starts = np.unique(np.r_[0, np.flatnonzero(cuts)])
    return list(zip(starts, np.r_[starts[1:], n]))


def load_motion(path):
    with np.load(path, allow_pickle=False) as source:
        required = {"positions", "timestamps", "visibility", "cuts"}
        if not required.issubset(source.files):
            raise ValueError(f"{path}: missing {sorted(required - set(source.files))}; legacy compressed-time data are not supported")
        data = {key: source[key] for key in source.files}
    p, t, v, c = (np.asarray(data[k]) for k in ("positions", "timestamps", "visibility", "cuts"))
    if p.ndim != 3 or p.shape[1:] != (33, 3) or not len(p):
        raise ValueError(f"{path}: positions must have nonempty shape (T,33,3)")
    if t.shape != (len(p),) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f"{path}: timestamps must be finite and strictly increasing")
    if v.shape != (len(p), 33) or c.shape != (len(p),):
        raise ValueError(f"{path}: invalid visibility/cuts shape")
    data.update(positions=p.astype(np.float32), timestamps=t.astype(np.float64),
                visibility=v.astype(np.float32), cuts=c.astype(bool))
    if "raw_positions" in data:
        original = np.asarray(data["raw_positions"])
        if original.shape != p.shape:
            raise ValueError(f"{path}: raw_positions must have the same shape as positions")
        data["raw_positions"] = original.astype(np.float32)
    return data


def repair_positions(positions, timestamps, visibility, cuts, config):
    cfg = resolve_config(config)
    p = np.asarray(positions, dtype=np.float64).copy()
    t = np.asarray(timestamps, dtype=np.float64)
    usable = np.isfinite(p).all(axis=-1) & np.isfinite(visibility) & (visibility >= cfg["min_visibility"])
    p[~usable] = np.nan
    interpolated = np.zeros(p.shape[:2], dtype=bool)
    for start, stop in shot_ranges(cuts):
        for joint in range(33):
            for lo, hi in runs(~np.isfinite(p[start:stop, joint]).all(axis=1)):
                left, right = start + lo - 1, start + hi
                if left < start or right >= stop or t[right] - t[left] > cfg["max_gap_sec"] + 1e-9:
                    continue
                alpha = ((t[left + 1:right] - t[left]) / (t[right] - t[left]))[:, None]
                p[left + 1:right, joint] = p[left, joint] + alpha * (p[right, joint] - p[left, joint])
                interpolated[left + 1:right, joint] = True
    return p.astype(np.float32), interpolated


def resample_motion(data, config):
    cfg = resolve_config(config)
    original = data.get("raw_positions", data["positions"])
    p, repaired = repair_positions(original, data["timestamps"], data["visibility"], data["cuts"], cfg)
    t = data["timestamps"]
    fps = float(cfg["target_fps"])
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fps + 1e-7)) + 1) / fps
    out = np.full((len(grid), 33, 3), np.nan, np.float32)
    shot_ids = np.full(len(grid), -1, np.int32)
    # Interpolation is restricted to finite runs, source shots, and bounded time gaps.
    for shot_id, (start, stop) in enumerate(shot_ranges(data["cuts"])):
        grid_mask = (grid >= t[start] - 1e-9) & (grid <= t[stop - 1] + 1e-9)
        shot_ids[grid_mask] = shot_id
        for joint in range(33):
            for lo, hi in runs(np.isfinite(p[start:stop, joint]).all(axis=1)):
                first, last = start + lo, start + hi
                breaks = np.flatnonzero(np.diff(t[first:last]) > max(cfg["max_gap_sec"], 1 / fps) + 1e-9) + first + 1
                boundaries = np.r_[first, breaks, last]
                for left, right in zip(boundaries[:-1], boundaries[1:]):
                    mask = grid_mask & (grid >= t[left] - 1e-9) & (grid <= t[right - 1] + 1e-9)
                    if right - left == 1:
                        mask &= np.isclose(grid, t[left], atol=1e-7)
                    for axis in range(3):
                        out[mask, joint, axis] = np.interp(grid[mask], t[left:right], p[left:right, joint, axis])
    if cfg["smoothing"] == "savgol":
        window = max(3, int(round(cfg["smoothing_window_sec"] * fps)))
        window += 1 - window % 2
        for shot_id in np.unique(shot_ids[shot_ids >= 0]):
            for joint in range(33):
                for left, right in runs((shot_ids == shot_id) & np.isfinite(out[:, joint]).all(axis=1)):
                    width = min(window, (right - left) // 2 * 2 - 1 if (right - left) % 2 == 0 else right - left)
                    if width > cfg["smoothing_polyorder"] and width >= 3:
                        out[left:right, joint] = savgol_filter(out[left:right, joint], width, cfg["smoothing_polyorder"], axis=0)
    return {"positions": out, "timestamps": grid, "shot_ids": shot_ids,
            "repaired_joint_samples": int(repaired.sum()), "source_start_sec": float(t[0]),
            "source_end_sec": float(t[-1] + 1 / float(np.asarray(data.get("fps", fps))))}


def window_features(positions, config):
    cfg = resolve_config(config)
    values = np.asarray(positions, dtype=np.float32).copy()
    if cfg["feature_mode"] != "xyz":
        pelvis = (values[:, 23] + values[:, 24]) / 2
        shoulder = (values[:, 11] + values[:, 12]) / 2
        scales = np.linalg.norm(shoulder - pelvis, axis=1)
        scales = scales[np.isfinite(scales) & (scales > 0.05)]
        if not len(scales):
            return np.zeros((len(values), 198 if cfg["feature_mode"] == "normalized_velocity" else 99), np.float32), False
        values = (values - pelvis[:, None, :]) / float(np.median(scales))
    features = [values.reshape(len(values), 99)]
    if cfg["feature_mode"] == "normalized_velocity":
        velocity = np.full_like(values, np.nan)
        if len(values) > 1:
            # Forward differences never convert a missing pose into a false velocity peak.
            velocity[1:] = np.diff(values, axis=0) * cfg["target_fps"]
            velocity[0] = velocity[1]
        features.append(velocity.reshape(len(values), 99))
    return np.nan_to_num(np.concatenate(features, axis=1), nan=0.0, posinf=0.0, neginf=0.0), True


def process_file(source, destination, config):
    """Save repaired poses on original timestamps; resampling remains shared by p2/p4."""
    cfg = resolve_config(config)
    data = load_motion(source)
    original = data.get("raw_positions", data["positions"]).copy()
    p, repaired = repair_positions(original, data["timestamps"], data["visibility"], data["cuts"], cfg)
    # Smoothing is performed during make_windows on the uniform target grid exactly once.
    # Preserve measured visibility and record repaired samples separately.
    data["positions"] = p
    data["raw_positions"] = original
    data["interpolated_mask"] = repaired
    meta = json.loads(str(data.get("metadata_json", "{}")))
    meta["postprocessing"] = {"repair": True, "config": cfg, "raw_positions_preserved": True,
                              "interpolated_joint_samples": int(repaired.sum()),
                              "smoothing_stage": "resampled windows", "ground_alignment": False,
                              "feature_input": "raw_positions; recompute once using p2/p4 configuration"}
    data["metadata_json"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **data)
    return destination
