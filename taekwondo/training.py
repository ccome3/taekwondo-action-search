"""Reproducible train/validation experiments; never reads test arrays."""

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import traceback

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from taekwondo.models import LABELS, build_model, count_parameters


DEFAULT_CONFIG = {
    "architecture": "mlp",
    "epochs": 30,
    "batch_size": 16,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "class_weight": "none",
    "selection_metric": "val_macro_f1",
    "patience": 0,
    "seeds": [42, 2026, 3407],
    "device": "auto",
    "num_threads": 2,
}


MIRROR_JOINTS = (0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13,
                16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27,
                30, 29, 32, 31)


def _resolve_augmentation(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("augmentation must be a dictionary or null.")
    unknown = set(value) - {"mirror_probability", "yaw_degrees"}
    if unknown:
        raise ValueError(f"Unknown augmentation settings: {sorted(unknown)}")
    result = {"mirror_probability": 0.0, "yaw_degrees": 0.0, **value}
    for key, maximum in (("mirror_probability", 1.0), ("yaw_degrees", 180.0)):
        if isinstance(result[key], bool):
            raise ValueError(f"Invalid augmentation {key}.")
        number = float(result[key])
        if not math.isfinite(number) or not 0 <= number <= maximum:
            raise ValueError(f"Invalid augmentation {key}.")
        result[key] = number
    return result


def _augmentation_enabled(config):
    return bool(config and (config["mirror_probability"] or config["yaw_degrees"]))


def transform_skeleton_batch(x, mirror_mask, yaw_radians):
    """Apply one anatomical mirror/y-up yaw transform to each complete window."""
    if x.ndim != 3 or x.shape[-1] != 99 or not x.is_floating_point():
        raise ValueError("Skeleton augmentation requires floating [batch, time, 99] XYZ input.")
    mirror_mask = torch.as_tensor(mirror_mask, dtype=torch.bool, device=x.device)
    yaw_radians = torch.as_tensor(yaw_radians, dtype=x.dtype, device=x.device)
    if mirror_mask.shape != (len(x),) or yaw_radians.shape != (len(x),):
        raise ValueError("Provide one mirror flag and yaw angle per complete window.")
    if not torch.isfinite(yaw_radians).all():
        raise ValueError("Yaw angles must be finite.")
    points = x.reshape(len(x), x.shape[1], 33, 3)
    permutation = torch.tensor(MIRROR_JOINTS, device=x.device)
    reflected = points.index_select(2, permutation) * x.new_tensor([-1, 1, 1])
    points = torch.where(mirror_mask[:, None, None, None], reflected, points)
    transformed = points.clone()
    cosine, sine = yaw_radians.cos()[:, None, None], yaw_radians.sin()[:, None, None]
    transformed[..., 0] = points[..., 0] * cosine + points[..., 2] * sine
    transformed[..., 2] = -points[..., 0] * sine + points[..., 2] * cosine
    return transformed.reshape_as(x)


def augment_skeleton_batch(x, config, generator):
    if not _augmentation_enabled(config):
        return x
    if x.device.type != "cpu" or generator is None or generator.device.type != "cpu":
        raise ValueError("Use CPU training batches and an explicit seeded CPU generator for augmentation.")
    probability = config["mirror_probability"]
    if probability in (0, 1):
        mirror = torch.full((len(x),), probability == 1, dtype=torch.bool)
    else:
        mirror = torch.rand(len(x), generator=generator) < probability
    yaw = torch.zeros(len(x), dtype=x.dtype)
    if config["yaw_degrees"]:
        yaw.uniform_(-math.radians(config["yaw_degrees"]),
                     math.radians(config["yaw_degrees"]), generator=generator)
    return transform_skeleton_batch(x, mirror, yaw)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_config(config=None):
    supplied = dict(config or {})
    augmentation = _resolve_augmentation(supplied.pop("augmentation", None))
    unknown = set(supplied) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown training settings: {sorted(unknown)}")
    result = {**DEFAULT_CONFIG, **supplied}
    for key in ("epochs", "batch_size", "num_threads"):
        if isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if isinstance(result["patience"], bool) or not isinstance(result["patience"], int) or result["patience"] < 0:
        raise ValueError("patience must be a nonnegative integer; zero disables early stopping.")
    for key in ("learning_rate", "weight_decay"):
        value = float(result[key])
        if not math.isfinite(value) or value < 0 or (key == "learning_rate" and value == 0):
            raise ValueError(f"Invalid {key}.")
        result[key] = value
    if result["architecture"] not in ("mlp", "temporal_cnn"):
        raise ValueError("architecture must be mlp or temporal_cnn.")
    if result["class_weight"] not in ("none", "balanced"):
        raise ValueError("class_weight must be none or balanced.")
    if result["selection_metric"] not in ("val_macro_f1", "val_accuracy"):
        raise ValueError("Model selection may use val_macro_f1 or val_accuracy only.")
    if result["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda.")
    seeds = result["seeds"]
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("Provide at least one seed.")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= 2**32 for seed in seeds):
        raise ValueError("Seeds must be integers in [0, 2**32).")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated seeds are not independent experiment runs.")
    result["seeds"] = list(seeds)
    if augmentation is not None:
        result["augmentation"] = augmentation
    return result


def set_reproducible_seed(seed, num_threads=2):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(num_threads)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_training_data(dataset_path, metadata_path=None):
    dataset_path = Path(dataset_path).resolve()
    metadata_path = Path(metadata_path).resolve() if metadata_path else dataset_path.with_name("metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("labels") != list(LABELS):
        raise ValueError(f"metadata.labels must be {list(LABELS)} in that order.")
    preprocessing = metadata.get("preprocessing")
    if not isinstance(preprocessing, dict) or not preprocessing:
        raise ValueError("Dataset metadata must contain its resolved preprocessing configuration.")
    if not isinstance(metadata.get("split_hash"), str) or not metadata["split_hash"]:
        raise ValueError("Dataset metadata must record split_hash.")
    splits = {}
    with np.load(dataset_path, allow_pickle=False) as archive:
        for split in ("train", "val"):
            arrays = {}
            for key in ("X", "y", "video_ids", "start_sec", "end_sec"):
                full_key = f"{key}_{split}"
                if full_key not in archive.files:
                    raise ValueError(f"Dataset is missing {full_key}.")
                arrays[key] = np.asarray(archive[full_key])
            x, y = arrays["X"], arrays["y"]
            if x.ndim != 3 or not len(x) or x.shape[1] < 1 or x.shape[2] < 1:
                raise ValueError(f"{split}: X must be a nonempty [N,T,F] array.")
            if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
                raise ValueError(f"{split}: X must contain finite floating point values.")
            if y.shape != (len(x),) or not np.issubdtype(y.dtype, np.integer):
                raise ValueError(f"{split}: y must be an integer [N] array.")
            if np.any((y < 0) | (y >= len(LABELS))):
                raise ValueError(f"{split}: label ID is outside the fixed label mapping.")
            for key in ("video_ids", "start_sec", "end_sec"):
                if arrays[key].shape != (len(x),):
                    raise ValueError(f"{split}: {key} must have shape [N].")
            if arrays["video_ids"].dtype.kind not in ("U", "S") or any(not str(v).strip() for v in arrays["video_ids"]):
                raise ValueError(f"{split}: video_ids must be nonempty strings.")
            start, end = arrays["start_sec"], arrays["end_sec"]
            if not np.isfinite(start).all() or not np.isfinite(end).all() or np.any(start < 0) or np.any(end <= start):
                raise ValueError(f"{split}: invalid original-video time bounds.")
            arrays["X"] = x.astype(np.float32, copy=False)
            arrays["y"] = y.astype(np.int64, copy=False)
            splits[split] = arrays
    if splits["train"]["X"].shape[1:] != splits["val"]["X"].shape[1:]:
        raise ValueError("Train and validation input shapes differ.")
    if set(splits["train"]["video_ids"]) & set(splits["val"]["video_ids"]):
        raise ValueError("The same video_id appears in train and validation.")
    if set(splits["train"]["y"]) != set(range(len(LABELS))):
        raise ValueError("Training data needs confirmed windows for all four classes.")
    frames, features = splits["train"]["X"].shape[1:]
    if preprocessing.get("window_frames") != frames:
        raise ValueError("Metadata window_frames does not match the dataset.")
    expected_features = {"xyz": 99, "normalized": 99, "normalized_velocity": 198}.get(preprocessing.get("feature_mode"))
    if features != expected_features:
        raise ValueError("Metadata feature_mode does not match the dataset feature dimension.")
    return splits, metadata


def _make_loader(arrays, batch_size, shuffle, seed):
    dataset = TensorDataset(torch.from_numpy(arrays["X"]), torch.from_numpy(arrays["y"]))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)


def _run_epoch(model, loader, device, weights, optimizer=None, augmentation=None,
               augmentation_generator=None):
    from taekwondo.evaluation import classification_metrics

    if optimizer is None and _augmentation_enabled(augmentation):
        raise ValueError("Skeleton augmentation is permitted only during optimizer training steps.")
    model.train(optimizer is not None)
    total_loss = total_weight = 0.0
    truths, predictions, probabilities = [], [], []
    for x, y in loader:
        if optimizer is not None:
            x = augment_skeleton_batch(x, augmentation, augmentation_generator)
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x)
            loss_items = nn.functional.cross_entropy(logits, y, weight=weights, reduction="none")
            denominator = weights[y].sum() if weights is not None else torch.tensor(len(y), device=device)
            loss = loss_items.sum() / denominator
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; no checkpoint selected from this epoch.")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        prob = torch.softmax(logits.detach(), dim=1).cpu().numpy()
        truths.extend(y.cpu().tolist())
        predictions.extend(prob.argmax(axis=1).tolist())
        probabilities.extend(prob.tolist())
        total_loss += float(loss_items.detach().sum().item())
        total_weight += float(denominator.detach().item())
    metrics = _json_safe(classification_metrics(truths, predictions, labels=list(LABELS)))
    metrics["loss"] = total_loss / total_weight
    return metrics, np.asarray(truths), np.asarray(predictions), np.asarray(probabilities)


def _save_predictions(path, arrays, truth, predicted, probabilities):
    fields = ["video_id", "start_sec", "end_sec", "true_label", "predicted_label"] + [f"prob_{label}" for label in LABELS]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in range(len(truth)):
            row = {
                "video_id": str(arrays["video_ids"][index]),
                "start_sec": float(arrays["start_sec"][index]),
                "end_sec": float(arrays["end_sec"][index]),
                "true_label": LABELS[int(truth[index])],
                "predicted_label": LABELS[int(predicted[index])],
            }
            row.update({f"prob_{label}": float(probabilities[index, i]) for i, label in enumerate(LABELS)})
            writer.writerow(row)


def _write_history(run_dir, history):
    _write_json(run_dir / "history.json", history)
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _save_checkpoint(path, checkpoint):
    temporary = Path(str(path) + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train_one_seed(splits, metadata, config, seed, run_dir, dataset_fingerprint):
    from taekwondo.evaluation import plot_confusion_matrix, plot_history

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    set_reproducible_seed(seed, config["num_threads"])
    requested_device = config["device"]
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested_device == "auto" else torch.device(requested_device)
    shape = splits["train"]["X"].shape
    model_config = {"architecture": config["architecture"], "input_features": int(shape[2]), "sequence_length": int(shape[1]), "num_classes": len(LABELS)}
    model = build_model(model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    weights = None
    if config["class_weight"] == "balanced":
        counts = np.bincount(splits["train"]["y"], minlength=len(LABELS))
        weights = torch.tensor(len(splits["train"]["y"]) / (len(LABELS) * counts), dtype=torch.float32, device=device)
    train_loader = _make_loader(splits["train"], config["batch_size"], True, seed)
    val_loader = _make_loader(splits["val"], config["batch_size"], False, seed)
    augmentation = config.get("augmentation")
    augmentation_generator = None
    if _augmentation_enabled(augmentation):
        if metadata["preprocessing"].get("feature_mode") != "normalized" or shape[2] != 99:
            raise ValueError("Skeleton augmentation currently supports normalized 99-feature XYZ only; velocity features are not supported.")
        augmentation_generator = torch.Generator(device="cpu").manual_seed(seed ^ 0x5EED1234)
    run_config = {
        **config, "seed": seed, "model_config": model_config,
        "preprocessing": metadata["preprocessing"], "labels": list(LABELS),
        "split_hash": metadata["split_hash"], "dataset_sha256": dataset_fingerprint,
        "dataset_kind": metadata.get("dataset_kind", "unspecified"),
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__), "device": str(device), "platform": platform.platform()},
        "parameter_count": count_parameters(model),
        "notes": "Deterministic on the recorded environment; cross-version/device bitwise equality is not promised.",
    }
    _write_json(run_dir / "config.json", run_config)
    history = []
    best_score, best_loss, best_epoch, stale = -math.inf, math.inf, 0, 0
    selected_key = config["selection_metric"].removeprefix("val_")
    for epoch in range(1, config["epochs"] + 1):
        train_metrics, _, _, _ = _run_epoch(model, train_loader, device, weights, optimizer,
                                           augmentation, augmentation_generator)
        val_metrics, _, _, _ = _run_epoch(model, val_loader, device, weights)
        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"], "val_loss": val_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"], "val_accuracy": val_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"], "val_macro_f1": val_metrics["macro_f1"],
        })
        score, loss = val_metrics[selected_key], val_metrics["loss"]
        if score > best_score or (score == best_score and loss < best_loss):
            best_score, best_loss, best_epoch, stale = score, loss, epoch, 0
            _save_checkpoint(run_dir / "best.pt", {
                "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "model_config": model_config,
                "preprocessing": _json_safe(metadata["preprocessing"]),
                "labels": list(LABELS), "seed": seed, "epoch": epoch,
                "selection_metric": config["selection_metric"],
                "metrics": {"train": train_metrics, "val": val_metrics},
                "split_hash": metadata["split_hash"],
                "dataset_sha256": dataset_fingerprint,
                "training_config": _json_safe(config),
                "dataset_kind": metadata.get("dataset_kind", "unspecified"),
            })
        else:
            stale += 1
        _write_history(run_dir, history)
        print(f"seed={seed} epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} val_loss={loss:.4f} val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}", flush=True)
        if config["patience"] and stale >= config["patience"]:
            break
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    final = {}
    for split in ("train", "val"):
        loader = _make_loader(splits[split], config["batch_size"], False, seed)
        metrics, truth, predicted, probabilities = _run_epoch(model, loader, device, weights)
        final[split] = metrics
        _save_predictions(run_dir / f"{split}_predictions.csv", splits[split], truth, predicted, probabilities)
        _write_json(run_dir / f"classification_report_{split}.json", metrics["classification_report"])
        plot_confusion_matrix(metrics["confusion_matrix"], list(LABELS), run_dir / f"confusion_matrix_{split}.png")
    result = {
        "seed": seed, "best_epoch": best_epoch, "epochs_completed": len(history),
        "selection_metric": config["selection_metric"], "selection_tiebreaker": "lower validation loss",
        "model_config": model_config, "split_hash": metadata["split_hash"],
        "parameter_count": count_parameters(model), "dataset_kind": metadata.get("dataset_kind", "unspecified"),
        "train": final["train"], "val": final["val"],
        "test_evaluated": False,
    }
    checkpoint["metrics"] = final
    checkpoint["state_dict"] = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    _save_checkpoint(run_dir / "best.pt", checkpoint)
    _write_json(run_dir / "metrics.json", result)
    plot_history(history, run_dir / "learning_curves.png")
    return result


def train_experiment(dataset_path, output_dir, config=None, metadata_path=None):
    config = resolve_config(config)
    splits, metadata = load_training_data(dataset_path, metadata_path)
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Experiment output directory is not empty; choose a new run name to preserve previous results.")
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _file_hash(dataset_path)
    _write_json(output_dir / "config.json", config)
    _write_json(output_dir / "dataset_metadata.json", metadata)
    status = {"status": "running", "started_at": _now(), "dataset": str(Path(dataset_path).resolve()), "dataset_sha256": fingerprint, "test_arrays_read": False, "completed_seeds": []}
    _write_json(output_dir / "status.json", status)
    results = []
    try:
        for seed in config["seeds"]:
            result = train_one_seed(splits, metadata, config, seed, output_dir / f"seed_{seed}", fingerprint)
            results.append(result)
            status["completed_seeds"].append(seed)
            _write_json(output_dir / "status.json", status)
        summary = {
            "architecture": config["architecture"], "seeds": config["seeds"],
            "split_hash": metadata["split_hash"], "selection_metric": config["selection_metric"],
            "dataset_kind": metadata.get("dataset_kind", "unspecified"),
            "std_definition": "population standard deviation (ddof=0) across seeds on one fixed split",
            "runs": results, "validation_summary": {}, "test_evaluated": False,
        }
        for key in ("loss", "accuracy", "macro_f1"):
            values = np.asarray([result["val"][key] for result in results], dtype=float)
            summary["validation_summary"][key] = {"mean": float(values.mean()), "std": float(values.std(ddof=0)), "values": values.tolist()}
        _write_json(output_dir / "summary.json", summary)
        status.update(status="completed", finished_at=_now())
        _write_json(output_dir / "status.json", status)
        return summary
    except Exception as exc:
        status.update(status="failed", finished_at=_now(), error=f"{type(exc).__name__}: {exc}")
        _write_json(output_dir / "status.json", status)
        (output_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
