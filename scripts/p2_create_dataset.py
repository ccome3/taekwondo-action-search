"""Course p2: grouped videos + confirmed time intervals -> labeled sequences."""
import argparse
import json
from pathlib import Path

from taekwondo.data import build_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations/segments.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/dataset"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--include-test", action="store_true", help="Only use after final model/settings are frozen")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    path, meta = build_dataset(args.manifest, args.annotations, args.output, config, args.include_test)
    print(json.dumps({"dataset": str(path), "counts": meta["counts"], "rejections": meta["rejections"]}, ensure_ascii=False, indent=2))
    for split in ("train", "val"):
        missing = [name for name, n in meta["counts"][split]["per_class"].items() if n == 0]
        if missing:
            raise SystemExit(f"Dataset requires review: {split} has no accepted windows for {missing}. Inspect annotations/quality; do not train on an incomplete label set.")


if __name__ == "__main__":
    main()
