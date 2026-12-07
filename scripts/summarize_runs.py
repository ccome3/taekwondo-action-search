"""Summarize real training runs without selecting a test-score winner."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from taekwondo.evaluation import plot_history, write_csv, write_json


def summarize(paths, allow_synthetic=False):
    records = []
    seen = set()
    for path in paths:
        resolved = Path(path).resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        metrics = json.loads(resolved.read_text(encoding="utf-8"))
        if "val" not in metrics or "seed" not in metrics:
            continue
        kind = str(metrics.get("dataset_kind", "unknown"))
        if any(word in kind.lower() for word in ["synthetic", "fixture", "smoke"]) and not allow_synthetic:
            continue
        config_path = resolved.parent / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        history_path = resolved.parent / "history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if history:
                plot_history(history, resolved.parent / "learning_curves.png")
        model_config = metrics.get("model_config", config.get("model_config", {}))
        family = resolved.parent.parent.name if resolved.parent.name.startswith("seed_") else resolved.parent.name
        preprocessing = metrics.get("preprocessing", config.get("preprocessing", {}))
        # Seed is deliberately excluded. Dataset, model and experiment config remain distinct.
        signature = {"family": family, "model_config": model_config, "preprocessing": preprocessing,
                     "split_hash": metrics.get("split_hash"), "dataset_kind": kind}
        group_hash = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
        val = metrics["val"]
        record = {
            "experiment": family, "group_id": group_hash, "seed": int(metrics["seed"]),
            "architecture": model_config.get("architecture", "unknown"),
            "dataset_kind": kind, "split_hash": metrics.get("split_hash", ""),
            "best_epoch": metrics.get("best_epoch"), "parameter_count": metrics.get("parameter_count"),
            "val_accuracy": val.get("accuracy"), "val_macro_f1": val.get("macro_f1"),
            "val_loss": val.get("loss", metrics.get("best_val_loss")), "run_path": str(resolved.parent),
        }
        records.append(record)
    groups = defaultdict(list)
    for row in records:
        groups[row["group_id"]].append(row)
    summary = []
    for group_id, runs in sorted(groups.items()):
        seeds = [r["seed"] for r in runs]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicated seed within {runs[0]['experiment']}; keep distinct experiments separate")
        row = {key: runs[0][key] for key in ["experiment", "group_id", "architecture", "dataset_kind", "split_hash", "parameter_count"]}
        row["n_seeds"] = len(seeds)
        row["seeds"] = ",".join(map(str, sorted(seeds)))
        for field in ["val_accuracy", "val_macro_f1", "val_loss"]:
            values = [float(r[field]) for r in runs if r[field] is not None]
            row[f"{field}_mean"] = float(np.mean(values)) if values else None
            row[f"{field}_std"] = float(np.std(values, ddof=0)) if values else None
        summary.append(row)
    return records, summary


def plot_comparison(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not summary:
        return
    labels = [f"{r['experiment']}\n(n={r['n_seeds']} seeds)" for r in summary]
    fig, axes = plt.subplots(1, 2, figsize=(max(8., len(summary) * 1.7), 4.2), constrained_layout=True)
    for ax, metric, title in zip(axes, ["val_accuracy", "val_macro_f1"], ["Validation accuracy", "Validation Macro-F1"]):
        means = [r[f"{metric}_mean"] or 0. for r in summary]
        std = [r[f"{metric}_std"] or 0. for r in summary]
        ax.bar(range(len(summary)), means, yerr=std, capsize=4, color="#356b9a", width=.64)
        ax.set(xticks=range(len(summary)), xticklabels=labels, ylim=(0, 1.05), ylabel=title)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=.18)
    fig.suptitle("Mean ± population standard deviation across fixed-split seeds")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="runs", help="Root containing seed run metrics.json files")
    parser.add_argument("--output", default="reports/experiment_summary")
    parser.add_argument("--allow-synthetic", action="store_true", help="Only for pipeline testing; never use as experimental evidence")
    args = parser.parse_args(argv)
    paths = sorted(Path(args.runs).rglob("metrics.json"))
    records, summary = summarize(paths, allow_synthetic=args.allow_synthetic)
    if not records:
        raise SystemExit("No eligible completed training runs found. No experimental results were generated.")
    out = Path(args.output)
    write_csv(out / "runs.csv", records)
    write_csv(out / "comparison.csv", summary)
    write_json(out / "summary.json", {"std_definition": "population standard deviation, ddof=0",
                                       "selection_source": "validation only", "runs": records, "groups": summary,
                                       "note": "Seeds share a source split and are not independent datasets. Unknown dataset_kind is not proof of real-video provenance."})
    plot_comparison(summary, out / "comparison.png")
    print(f"Summarized {len(records)} runs in {len(summary)} configurations: {out}")


if __name__ == "__main__":
    main()
