"""Classification and interval evaluation with explicit abstentions and source counts."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import accuracy_score, classification_report
from taekwondo.data import manifest_split_hash

LABELS = ["block", "kick", "punch", "background"]
ACTION_LABELS = LABELS[:3]
UNKNOWN = "unknown"


def _label_array(values: Iterable, labels: Sequence[str]) -> np.ndarray:
    result = []
    for value in values:
        if isinstance(value, (int, np.integer)):
            if int(value) == -1:
                result.append(UNKNOWN)
            elif 0 <= int(value) < len(labels):
                result.append(labels[int(value)])
            else:
                raise ValueError(f"Class index out of range: {value}")
        else:
            value = str(value)
            if value not in [*labels, UNKNOWN]:
                raise ValueError(f"Unknown class label: {value}")
            result.append(value)
    return np.asarray(result, dtype=str)


def validate_prediction_split(prediction: dict, expected_split_hash: str):
    recorded_hash = prediction.get("metadata", {}).get("split_hash")
    if not recorded_hash or recorded_hash != expected_split_hash:
        raise ValueError("Prediction checkpoint split_hash does not match the frozen evaluation manifest; do not reassign sources after training")


def classification_metrics(y_true, y_pred, labels: Sequence[str] = LABELS) -> dict:
    """Unknown predictions count as errors; unknown ground truth is not permitted."""
    labels = list(labels)
    truth, prediction = _label_array(y_true, labels), _label_array(y_pred, labels)
    if len(truth) != len(prediction):
        raise ValueError("Prediction and ground-truth lengths differ")
    if UNKNOWN in truth:
        raise ValueError("Exclude uncertain ground truth before evaluation")
    report = classification_report(
        truth, prediction, labels=labels, target_names=labels,
        output_dict=True, zero_division=0,
    ) if len(truth) else {
        **{x: {"precision": 0., "recall": 0., "f1-score": 0., "support": 0} for x in labels},
        "macro avg": {"precision": 0., "recall": 0., "f1-score": 0., "support": 0},
        "weighted avg": {"precision": 0., "recall": 0., "f1-score": 0., "support": 0},
    }
    abstentions = prediction == UNKNOWN
    columns = labels + ([UNKNOWN] if np.any(abstentions) else [])
    matrix = np.zeros((len(labels), len(columns)), dtype=int)
    for actual, predicted in zip(truth, prediction):
        matrix[labels.index(actual), columns.index(predicted)] += 1
    covered = ~abstentions
    accuracy = float(accuracy_score(truth, prediction)) if len(truth) else None
    report["accuracy"] = accuracy
    return {
        "n_samples": int(len(truth)), "accuracy": accuracy,
        "macro_f1": float(report["macro avg"]["f1-score"]) if len(truth) else None,
        "weighted_f1": float(report["weighted avg"]["f1-score"]) if len(truth) else None,
        "coverage": float(np.mean(covered)) if len(truth) else None,
        "abstentions": int(np.sum(abstentions)),
        "covered_accuracy": float(accuracy_score(truth[covered], prediction[covered])) if np.any(covered) else None,
        "confusion_matrix": matrix.tolist(), "confusion_rows": labels,
        "confusion_columns": columns, "classification_report": report,
    }


def plot_confusion_matrix(matrix, labels: Sequence[str], path, *, column_labels=None, title="Confusion matrix"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != len(labels):
        raise ValueError("Confusion matrix dimensions do not match labels")
    column_labels = list(column_labels or labels)
    if matrix.shape[1] == len(labels) + 1 and column_labels == list(labels):
        column_labels.append(UNKNOWN)
    if matrix.shape[1] != len(column_labels):
        raise ValueError("Confusion matrix column labels do not match")
    fig, ax = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(im, ax=ax, shrink=.8, label="Windows")
    ax.set(xticks=range(len(column_labels)), yticks=range(len(labels)),
           xticklabels=column_labels, yticklabels=labels,
           xlabel="Predicted class", ylabel="True class", title=title)
    cutoff = float(matrix.max()) / 2 if matrix.size else 0
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, f"{int(value)}", ha="center", va="center",
                color="white" if value > cutoff and cutoff > 0 else "#172238")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_history(history: Sequence[dict], path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not history:
        raise ValueError("History is empty")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), constrained_layout=True)
    epochs = [row["epoch"] for row in history]
    for ax, key, title in zip(axes, ["loss", "accuracy", "macro_f1"], ["Cross-entropy loss", "Accuracy", "Macro-F1"]):
        for prefix, color in [("train", "#5483ba"), ("val", "#c85b49")]:
            field = f"{prefix}_{key}"
            if all(field in row for row in history):
                ax.plot(epochs, [row[field] for row in history], color=color, label=prefix, linewidth=1.8)
        ax.set(xlabel="Epoch", ylabel=title)
        if key != "loss":
            ax.set_ylim(0, 1.02)
        ax.grid(alpha=.18)
        ax.legend(frameon=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def temporal_iou(a: dict, b: dict) -> float:
    left = max(float(a["start_sec"]), float(b["start_sec"]))
    right = min(float(a["end_sec"]), float(b["end_sec"]))
    intersection = max(0., right - left)
    union = max(float(a["end_sec"]), float(b["end_sec"])) - min(float(a["start_sec"]), float(b["start_sec"]))
    return intersection / union if union > 0 else 0.


def _check_interval(row: dict):
    start, end = float(row["start_sec"]), float(row["end_sec"])
    if not np.isfinite([start, end]).all() or start < 0 or end <= start:
        raise ValueError(f"Invalid interval: {row}")


def match_events(predictions: Sequence[dict], truth: Sequence[dict], iou_threshold: float = .5) -> dict:
    """Maximum-cardinality, then maximum-IoU one-to-one matching per class."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    for row in [*predictions, *truth]:
        _check_interval(row)
    overlap = np.zeros((len(predictions), len(truth)), dtype=float)
    for pi, prediction in enumerate(predictions):
        for gi, target in enumerate(truth):
            if prediction["label"] == target["label"]:
                overlap[pi, gi] = temporal_iou(prediction, target)
    eligible = overlap + 1e-12 >= iou_threshold
    weight = np.where(eligible, 1. + overlap / (max(len(predictions), len(truth), 1) + 1.), 0.)
    pairs = []
    if weight.size:
        pred_indices, true_indices = linear_sum_assignment(weight, maximize=True)
        for pi, gi in zip(pred_indices, true_indices):
            if not eligible[pi, gi]:
                continue
            prediction, target = predictions[pi], truth[gi]
            pairs.append({
                "prediction_index": int(pi), "truth_index": int(gi),
                "label": target["label"], "iou": float(overlap[pi, gi]),
                "start_error_sec": float(prediction["start_sec"]) - float(target["start_sec"]),
                "end_error_sec": float(prediction["end_sec"]) - float(target["end_sec"]),
            })
    matched_p = {x["prediction_index"] for x in pairs}
    matched_g = {x["truth_index"] for x in pairs}
    return {"matches": pairs,
            "false_positive_indices": [i for i in range(len(predictions)) if i not in matched_p],
            "false_negative_indices": [i for i in range(len(truth)) if i not in matched_g]}


def _event_scores(tp: int, fp: int, fn: int, duration_sec: float, matches: Sequence[dict]) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "support": tp + fn, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
        "false_positives_per_minute": fp * 60 / duration_sec if duration_sec > 0 else None,
        "mean_matched_iou": float(np.mean([m["iou"] for m in matches])) if matches else None,
        "start_mae_sec": float(np.mean([abs(m["start_error_sec"]) for m in matches])) if matches else None,
        "end_mae_sec": float(np.mean([abs(m["end_error_sec"]) for m in matches])) if matches else None,
    }


def event_metrics(predictions: Sequence[dict], truth: Sequence[dict], duration_sec: float,
                  iou_threshold: float = .5, labels: Sequence[str] = ACTION_LABELS) -> dict:
    if not np.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError("Scored duration must be positive")
    predictions = [x for x in predictions if x["label"] in labels]
    truth = [x for x in truth if x["label"] in labels]
    matching = match_events(predictions, truth, iou_threshold)
    matches = matching["matches"]
    by_class = {}
    for label in labels:
        selected = [m for m in matches if m["label"] == label]
        fp = sum(predictions[i]["label"] == label for i in matching["false_positive_indices"])
        fn = sum(truth[i]["label"] == label for i in matching["false_negative_indices"])
        by_class[label] = _event_scores(len(selected), fp, fn, duration_sec, selected)
    overall = _event_scores(len(matches), len(matching["false_positive_indices"]), len(matching["false_negative_indices"]), duration_sec, matches)
    return {"iou_threshold": iou_threshold, "matching": "maximum cardinality then total IoU; class-aware one-to-one",
            "scored_duration_sec": float(duration_sec), "overall": overall, "per_class": by_class,
            "macro_f1": float(np.mean([x["f1"] for x in by_class.values()])),
            **matching, "predictions": list(predictions), "truth": list(truth)}


def read_annotations(path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["start_sec"], row["end_sec"] = float(row["start_sec"]), float(row["end_sec"])
        _check_interval(row)
        if row["label"] not in LABELS:
            raise ValueError(f"Unsupported annotation label: {row['label']}")
        if row.get("status") not in {"confirmed", "uncertain"}:
            raise ValueError("Annotation status must be confirmed or uncertain")
    return rows


def confirmed_regions(annotations: Sequence[dict], duration_sec: float) -> tuple[list[dict], list[tuple[float, float]]]:
    reviewed = sorted([dict(row) for row in annotations], key=lambda x: float(x["start_sec"]))
    previous_end = -1.
    for row in reviewed:
        _check_interval(row)
        if row.get("status") not in {"confirmed", "uncertain"}:
            raise ValueError("Annotation status must be confirmed or uncertain")
        if row.get("label") not in LABELS:
            raise ValueError(f"Unsupported annotation label: {row.get('label')}")
        if float(row["end_sec"]) > duration_sec + 1e-3:
            raise ValueError("Annotation extends beyond video duration")
        if float(row["start_sec"]) < previous_end - 1e-8:
            raise ValueError("Reviewed annotations overlap; resolve confirmed/uncertain boundaries first")
        previous_end = float(row["end_sec"])
    confirmed = [row for row in reviewed if row["status"] == "confirmed"]
    regions: list[tuple[float, float]] = []
    for row in confirmed:
        start, end = float(row["start_sec"]), min(duration_sec, float(row["end_sec"]))
        if regions and start <= regions[-1][1] + 1e-8:
            regions[-1] = (regions[-1][0], end)
        else:
            regions.append((start, end))
    return confirmed, regions


def _window_label(window: dict, annotations: Sequence[dict], purity: float):
    start, end = float(window["start_sec"]), float(window["end_sec"])
    center = (start + end) / 2
    candidates = [row for row in annotations if float(row["start_sec"]) <= center < float(row["end_sec"])]
    if not candidates:
        return None
    label = candidates[0]["label"]
    overlap = sum(max(0., min(end, float(row["end_sec"])) - max(start, float(row["start_sec"]))) for row in annotations if row["label"] == label)
    return label if overlap / (end - start) + 1e-10 >= purity else None


def evaluate_prediction(prediction: dict, annotations: Sequence[dict], *, iou_threshold=.5,
                        window_label_purity=.8, allow_partial_annotations=False) -> dict:
    """Evaluate a real p4 JSON. Complete continuous-video annotation is the default."""
    duration = float(prediction["duration_sec"])
    if duration <= 0 or not np.isfinite(duration):
        raise ValueError("Video duration is invalid")
    if prediction.get("labels") != LABELS:
        raise ValueError("Prediction label order does not match evaluation label order")
    if not 0 < window_label_purity <= 1:
        raise ValueError("Window label purity must be in (0, 1]")
    confirmed, regions = confirmed_regions(annotations, duration)
    scored_duration = sum(end - start for start, end in regions)
    if scored_duration <= 0:
        raise ValueError("No confirmed ground truth for this video")
    complete = duration - scored_duration <= 1e-3
    if not complete and not allow_partial_annotations:
        raise ValueError(f"Video {prediction['video_id']} has unannotated/uncertain time: {duration-scored_duration:.3f}s. Annotate background too, or explicitly allow partial evaluation.")
    scored_predictions = []
    for segment in prediction.get("segments", []):
        _check_interval(segment)
        if float(segment["end_sec"]) > duration + 1e-3:
            raise ValueError("Predicted event extends beyond the original video duration")
        if segment["label"] not in ACTION_LABELS:
            raise ValueError("Search segments must contain action labels only")
        for left, right in regions:
            start, end = max(left, float(segment["start_sec"])), min(right, float(segment["end_sec"]))
            if end > start:
                scored_predictions.append({**segment, "start_sec": start, "end_sec": end,
                                           "clipped_to_annotation": start != float(segment["start_sec"]) or end != float(segment["end_sec"])})
    events = event_metrics(scored_predictions, confirmed, scored_duration, iou_threshold)
    truth, operational, raw, valid_truth, valid_raw = [], [], [], [], []
    rows = []
    rejected = 0
    for window in prediction.get("windows", []):
        _check_interval(window)
        actual = _window_label(window, confirmed, window_label_purity)
        if actual is None:
            rejected += 1
            continue
        is_valid = bool(window.get("valid", False))
        probs = np.asarray(window.get("probabilities", []), dtype=float)
        if probs.shape != (len(LABELS),) or not np.isfinite(probs).all():
            raise ValueError("Window probabilities must be four finite values")
        if np.any(probs < 0) or (is_valid and not np.isclose(probs.sum(), 1., atol=1e-3)):
            raise ValueError("Valid window probabilities must form a distribution")
        proposed = str(window["label"]) if is_valid else UNKNOWN
        if proposed not in [*LABELS, UNKNOWN]:
            raise ValueError(f"Unsupported predicted label: {proposed}")
        classifier = LABELS[int(np.argmax(probs))] if is_valid else UNKNOWN
        truth.append(actual); operational.append(proposed); raw.append(classifier)
        if is_valid:
            valid_truth.append(actual); valid_raw.append(classifier)
        rows.append({"video_id": prediction["video_id"], "start_sec": float(window["start_sec"]),
                     "end_sec": float(window["end_sec"]), "true_label": actual, "model_label": classifier,
                     "operating_label": proposed, "valid_pose": is_valid, "confidence": float(window.get("confidence", 0.))})
    return {
        "video_id": prediction["video_id"], "duration_sec": duration,
        "annotation_coverage": scored_duration / duration, "complete_annotation": complete,
        "window_label_purity": window_label_purity, "excluded_ambiguous_or_unannotated_windows": rejected,
        "model_on_valid_windows": classification_metrics(valid_truth, valid_raw),
        "model_with_pose_abstentions": classification_metrics(truth, raw),
        "operating_with_abstentions": classification_metrics(truth, operational),
        "events": events, "window_predictions": rows,
    }


def aggregate_evaluations(results: Sequence[dict]) -> dict:
    if not results:
        raise ValueError("No evaluated videos")
    ids = [r["video_id"] for r in results]
    if len(set(ids)) != len(ids):
        raise ValueError("Each original prediction video must be evaluated once")
    rows = [row for result in results for row in result["window_predictions"]]
    truth = [row["true_label"] for row in rows]
    valid = [row for row in rows if row["valid_pose"]]
    duration = sum(r["events"]["scored_duration_sec"] for r in results)
    matches = [m for r in results for m in r["events"]["matches"]]
    by_class = {}
    for label in ACTION_LABELS:
        counts = [r["events"]["per_class"][label] for r in results]
        by_class[label] = _event_scores(sum(c["true_positives"] for c in counts),
                                       sum(c["false_positives"] for c in counts),
                                       sum(c["false_negatives"] for c in counts),
                                       duration, [m for m in matches if m["label"] == label])
    counts = [r["events"]["overall"] for r in results]
    overall = _event_scores(sum(c["true_positives"] for c in counts), sum(c["false_positives"] for c in counts),
                            sum(c["false_negatives"] for c in counts), duration, matches)
    return {
        "n_original_videos": len(results), "video_ids": ids, "scored_duration_sec": duration,
        "window_metrics_note": "Pooled overlapping windows are correlated; the source-video count is reported separately.",
        "model_on_valid_windows": classification_metrics([r["true_label"] for r in valid], [r["model_label"] for r in valid]),
        "model_with_pose_abstentions": classification_metrics(truth, [r["model_label"] for r in rows]),
        "operating_with_abstentions": classification_metrics(truth, [r["operating_label"] for r in rows]),
        "events": {"overall": overall, "per_class": by_class,
                   "macro_f1": float(np.mean([c["f1"] for c in by_class.values()])),
                   "iou_threshold": results[0]["events"]["iou_threshold"]},
        "per_video": [{"video_id": r["video_id"], "annotation_coverage": r["annotation_coverage"],
                       "model_macro_f1": r["model_on_valid_windows"]["macro_f1"],
                       "operating_accuracy": r["operating_with_abstentions"]["accuracy"],
                       "operating_coverage": r["operating_with_abstentions"]["coverage"],
                       "event_f1": r["events"]["overall"]["f1"]} for r in results],
    }


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows: Sequence[dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
