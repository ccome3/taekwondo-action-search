"""Train the course MLP or the temporal CNN, using train/val only."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from taekwondo.training import train_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Built dataset.npz; test arrays are never read.")
    parser.add_argument("--metadata", type=Path, help="Defaults to metadata.json beside the dataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_mlp.json"))
    parser.add_argument("--output", type=Path, help="New experiment directory under runs is recommended.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override configuration seeds.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.seeds is not None:
        config["seeds"] = args.seeds
    if args.device is not None:
        config["device"] = args.device
    output = args.output or Path("runs") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + config.get("architecture", "mlp"))
    summary = train_experiment(args.dataset, output, config, args.metadata)
    print(json.dumps({"output": str(output.resolve()), "validation_summary": summary["validation_summary"], "test_evaluated": False}, indent=2))


if __name__ == "__main__":
    main()
