"""Course p1, extended from Assignment 3: preserve every frame, timestamp and cut."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from taekwondo.data import read_manifest, resolve_path


def _cut_features(frame, cv2):
    small = cv2.resize(frame, (160, 90))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return small, hist


def extract_3d_keypoints(video_path, output_path, model_complexity=1, smooth_landmarks=False,
                         auto_cuts=True, cut_frames=None, source_url=None, max_width=640,
                         start_sec=0.0, end_sec=None, overwrite=False):
    import cv2
    import mediapipe as mp

    video_path, output_path = Path(video_path), Path(output_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if start_sec < 0 or (end_sec is not None and end_sec <= start_sec):
        raise ValueError("Require 0 <= start_sec < end_sec")
    if max_width < 0:
        raise ValueError("max_width must be nonnegative (0 = original size)")
    params = {"model_complexity": model_complexity, "smooth_landmarks": smooth_landmarks,
              "auto_cuts": auto_cuts, "cut_frames": list(cut_frames or []), "max_width": max_width,
              "start_sec": start_sec, "end_sec": end_sec}
    digest = hashlib.sha256()
    with video_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    video_hash = digest.hexdigest()
    if output_path.exists() and not overwrite:
        with np.load(output_path, allow_pickle=False) as prior:
            meta = json.loads(str(prior["metadata_json"]))
        if meta.get("source_sha256") == video_hash and meta.get("extraction_config") == params:
            print(f"Reusing matching keypoints: {output_path}", flush=True)
            return output_path
        raise FileExistsError(f"{output_path} has different source/config; use a new path or --overwrite")
    if not hasattr(mp, "solutions"):
        raise RuntimeError("This extractor uses MediaPipe 0.10.21 legacy Pose; install the pinned requirements")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Video FPS is invalid; normalize the source video first")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_frame = int(np.floor(start_sec * fps))
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    forced = set(int(f) for f in (cut_frames or []))
    if any(f < 0 for f in forced):
        cap.release()
        raise ValueError("Cut frame indices must be nonnegative")
    world, images, confidences, times, cuts, detected, frame_ids, cut_scores = [], [], [], [], [], [], [], []
    pose, previous, fallbacks = None, None, 0
    try:
        index = start_frame
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            if not np.isfinite(timestamp) or timestamp < start_sec - 1 / fps or (times and timestamp <= times[-1]):
                timestamp = index / fps if not times else max(index / fps, times[-1] + 1 / fps)
                fallbacks += 1
            if end_sec is not None and timestamp >= end_sec:
                break
            current = _cut_features(frame, cv2)
            hist_change = pixel_change = 0.0
            if previous is not None:
                hist_change = float(cv2.compareHist(previous[1], current[1], cv2.HISTCMP_BHATTACHARYYA))
                pixel_change = float(np.abs(current[0].astype(float) - previous[0]).mean() / 255)
            cut = not world or index in forced or bool(auto_cuts and hist_change > 0.65 and pixel_change > 0.22)
            if cut:
                if pose is not None:
                    pose.close()
                pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=model_complexity,
                    smooth_landmarks=smooth_landmarks, enable_segmentation=False,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            view = frame
            if max_width and width > max_width:
                view = cv2.resize(frame, (max_width, max(1, round(height * max_width / width))))
            result = pose.process(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            points, image_points = np.full((33, 3), np.nan, np.float32), np.full((33, 3), np.nan, np.float32)
            visibility = np.zeros(33, np.float32)
            found = result.pose_world_landmarks is not None
            if found:
                points[:] = [(p.x, -p.y, p.z) for p in result.pose_world_landmarks.landmark]
                visibility[:] = [p.visibility for p in result.pose_world_landmarks.landmark]
                if result.pose_landmarks:
                    image_points[:] = [(p.x, p.y, p.z) for p in result.pose_landmarks.landmark]
            world.append(points)
            images.append(image_points)
            confidences.append(visibility)
            times.append(timestamp)
            cuts.append(cut)
            detected.append(found)
            frame_ids.append(index)
            cut_scores.append((hist_change, pixel_change))
            previous = current
            index += 1
            if len(world) % 300 == 0:
                print(f"{video_path.name}: {len(world)} frames, source time {timestamp:.1f}s", flush=True)
    finally:
        cap.release()
        if pose is not None:
            pose.close()
    if not world:
        raise ValueError("No decodable frames within the requested source-time range")
    metadata = {"source_video": str(video_path.resolve()), "source_url": source_url, "source_sha256": video_hash,
        "fps": fps, "width": width, "height": height, "decoded_frames": len(world), "reported_frames": total,
        "detected_frames": int(sum(detected)), "timestamp_fallbacks": fallbacks,
        "source_start_sec": float(times[0]), "source_end_sec": float(times[-1] + 1 / fps),
        "full_video_duration_sec": total / fps, "extraction_config": params,
        "coordinate_system": "MediaPipe hip-midpoint origin, meters, y-up (original y sign inverted)",
        "cut_frame_indices": np.asarray(frame_ids)[np.asarray(cuts)].tolist(),
        "cut_detection_note": "Histogram and pixel-change heuristic; manually review flagged boundaries",
        "timestamp_note": "OpenCV presentation time, original-frame/FPS fallback recorded; no detection-based frame removal",
        "mediapipe_version": mp.__version__, "opencv_version": cv2.__version__, "ground_truth_available": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, positions=np.stack(world), visibility=np.stack(confidences),
        image_landmarks=np.stack(images), timestamps=np.asarray(times, np.float64), fps=np.asarray(fps),
        frame_ids=np.asarray(frame_ids), detected=np.asarray(detected), cuts=np.asarray(cuts),
        cut_scores=np.asarray(cut_scores), metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    output_path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output_path}: detected {sum(detected)}/{len(world)} frames", flush=True)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-complexity", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--smooth-landmarks", action="store_true")
    parser.add_argument("--no-auto-cuts", action="store_true")
    parser.add_argument("--cut-frames", type=int, nargs="*", default=[])
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float)
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = dict(model_complexity=args.model_complexity, smooth_landmarks=args.smooth_landmarks,
                  auto_cuts=not args.no_auto_cuts, cut_frames=args.cut_frames, max_width=args.max_width,
                  start_sec=args.start_sec, end_sec=args.end_sec, overwrite=args.overwrite)
    if args.video:
        output = args.output or Path("data/raw_keypoints") / (args.video.stem + ".npz")
        if output.suffix != ".npz":
            output = output / (args.video.stem + ".npz")
        extract_3d_keypoints(args.video, output, **config)
    else:
        for row in read_manifest(args.manifest):
            if row["split"] not in args.splits:
                continue
            output = args.output / (row["video_id"] + ".npz") if args.output else resolve_path(row["keypoints_path"])
            extract_3d_keypoints(resolve_path(row["video_path"]), output, source_url=row.get("url"), **config)


if __name__ == "__main__":
    main()
