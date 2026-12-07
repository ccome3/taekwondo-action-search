"""Course p1_2: confidence-aware short-gap repair without compressing time."""
import argparse
import csv
import json
from pathlib import Path

from taekwondo.data import ROOT, read_manifest, resolve_path
from taekwondo.preprocessing import process_file


def process_manifest(manifest_path, output, config=None, splits=("train", "val"), write_manifest=None):
    manifest_path, output = Path(manifest_path), Path(output)
    if write_manifest is not None and Path(write_manifest).resolve() == manifest_path.resolve():
        raise ValueError("--write-manifest must differ from the original manifest path")
    rows = read_manifest(manifest_path)
    for row in rows:
        if row["split"] not in splits:
            continue
        destination = process_file(resolve_path(row["keypoints_path"]), output / (row["video_id"] + ".npz"), config)
        if not destination.is_file():
            raise FileNotFoundError(f"Postprocessing did not create {destination}")
        absolute = destination.resolve()
        try:
            row["keypoints_path"] = absolute.relative_to(ROOT).as_posix()
        except ValueError:
            row["keypoints_path"] = str(absolute)
        print(destination)
    if write_manifest is not None:
        destination = Path(write_manifest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(destination)
        print(f"Saved processed manifest: {destination}; unprocessed rows retain their original paths")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--write-manifest", type=Path, help="Write a separate manifest with only successfully processed paths changed")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val"])
    args = parser.parse_args()
    if bool(args.input) == bool(args.manifest):
        parser.error("Choose exactly one of --input and --manifest")
    if args.write_manifest and not args.manifest:
        parser.error("--write-manifest requires --manifest")
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if args.input:
        destination = args.output if args.output.suffix == ".npz" else args.output / args.input.name
        print(process_file(args.input, destination, config))
    else:
        process_manifest(args.manifest, args.output, config, args.splits, args.write_manifest)
        if not args.write_manifest:
            print("Use --write-manifest PATH to connect the processed files to p2 without editing the original manifest.")


if __name__ == "__main__":
    main()
