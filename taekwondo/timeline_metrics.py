"""Exact duration-weighted classification on fixed, confirmed source-time regions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .evaluation import LABELS, UNKNOWN, confirmed_regions


def _matrix_metrics(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 5) or np.any(matrix < 0) or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonnegative finite 4x5 duration confusion matrix")
    support, predicted = matrix.sum(axis=1), matrix[:, :4].sum(axis=0)
    total, accepted = float(matrix.sum()), float(matrix[:, :4].sum())
    if total <= 0:
        raise ValueError("No confirmed time to evaluate")
    report = {}
    for i, label in enumerate(LABELS):
        tp = float(matrix[i, i])
        precision = tp / predicted[i] if predicted[i] else 0.
        recall = tp / support[i] if support[i] else 0.
        report[label] = {"precision": precision, "recall": recall,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
                         "support_sec": float(support[i]), "predicted_sec": float(predicted[i])}
    correct = float(np.trace(matrix[:, :4]))
    return {"scored_duration_sec": total, "accepted_duration_sec": accepted,
            "accuracy": correct / total, "macro_f1": float(np.mean([r["f1"] for r in report.values()])),
            "coverage": accepted / total, "covered_accuracy": correct / accepted if accepted else None,
            "confusion_matrix_seconds": matrix.tolist(), "confusion_rows": LABELS,
            "confusion_columns": LABELS + [UNKNOWN], "per_class": report}


def duration_classification_metrics(prediction, annotations):
    """Integrate timeline labels over confirmed ground truth; unpredicted time abstains."""
    duration = float(prediction["duration_sec"])
    if not np.isfinite(duration) or duration <= 0 or prediction.get("labels") != LABELS:
        raise ValueError("Invalid prediction duration or label mapping")
    truth, _ = confirmed_regions(annotations, duration)
    original_cells = sorted(prediction.get("timeline", []), key=lambda row: float(row["start_sec"]))
    cells, zero_duration = [], 0
    previous_end = -1.
    for row in original_cells:
        start, end = float(row["start_sec"]), float(row["end_sec"])
        if not np.isfinite([start, end]).all() or start < 0 or end < start or end > duration + 1e-3:
            raise ValueError("Invalid timeline interval")
        if end == start:
            # JSON timestamps are rounded to microseconds; a cut edge may collapse.
            zero_duration += 1
            continue
        if start < previous_end - 1e-8:
            raise ValueError("Timeline cells overlap; duration cannot be counted twice")
        if row["label"] not in LABELS + [UNKNOWN]:
            raise ValueError("Unsupported timeline label")
        previous_end = end
        cells.append(row)
    matrix = np.zeros((4, 5), dtype=float)
    first = 0
    for target in truth:
        left, right = float(target["start_sec"]), float(target["end_sec"])
        actual = LABELS.index(target["label"])
        while first < len(cells) and float(cells[first]["end_sec"]) <= left:
            first += 1
        accounted = 0.
        for cell in cells[first:]:
            if float(cell["start_sec"]) >= right:
                break
            overlap = max(0., min(right, float(cell["end_sec"])) - max(left, float(cell["start_sec"])))
            if not overlap:
                continue
            label = cell["label"] if cell.get("valid", True) else UNKNOWN
            predicted = LABELS.index(label) if label in LABELS else 4
            matrix[actual, predicted] += overlap
            accounted += overlap
        if accounted > right - left + 1e-7:
            raise ValueError("Timeline overlap double-counted confirmed time")
        matrix[actual, 4] += max(0., right - left - accounted)
    signature = [[prediction["video_id"], float(row["start_sec"]), float(row["end_sec"]), row["label"]]
                 for row in truth]
    digest = hashlib.sha256(json.dumps(signature, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return {"video_id": prediction["video_id"], **_matrix_metrics(matrix),
            "annotation_time_sha256": digest, "confirmed_intervals": len(truth),
            "zero_duration_cells_ignored": zero_duration,
            "definition": "Exact intersection duration in seconds; fixed confirmed time, no sampling grid. Unknown and uncovered time count as errors.",
            "annotation_intervals": signature}


def aggregate_duration_metrics(results):
    if not results:
        raise ValueError("No duration evaluations")
    ids = [row["video_id"] for row in results]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source video in duration evaluation")
    matrix = sum((np.asarray(row["confusion_matrix_seconds"]) for row in results), np.zeros((4, 5)))
    signatures = sorted((row["video_id"], row["annotation_time_sha256"]) for row in results)
    return {**_matrix_metrics(matrix), "n_original_videos": len(ids),
            "video_ids": ids, "per_video": list(results),
            "annotation_time_sha256": hashlib.sha256(json.dumps(signatures, separators=(",", ":")).encode()).hexdigest(),
            "aggregation": "Pooled confirmed seconds; per-video metrics also retained. This is not independent-frame sample accuracy.",
            "mean_video_accuracy": float(np.mean([row["accuracy"] for row in results]))}


def plot_duration_confusion(matrix, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matrix = np.asarray(matrix, dtype=float)
    _matrix_metrics(matrix)
    fig, ax = plt.subplots(figsize=(7.5, 4.9), constrained_layout=True)
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set(xticks=range(5), xticklabels=LABELS + [UNKNOWN], yticks=range(4), yticklabels=LABELS,
           xlabel="Predicted label", ylabel="Confirmed label", title="Timeline confusion: confirmed seconds")
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(c, r, f"{value:.2f}", ha="center", va="center", color="white" if value > matrix.max()/2 else "#172238")
    fig.colorbar(im, ax=ax, label="Seconds")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
