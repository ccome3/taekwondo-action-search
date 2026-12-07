"""Verify rebuilt dataset values without distributing derived NPZ caches."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_fingerprint(dataset):
    arrays = {}
    with np.load(dataset, allow_pickle=False) as data:
        for name in sorted(data.files):
            value = data[name]
            arrays[name] = {"shape": list(value.shape), "dtype": value.dtype.str,
                            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest()}
    return {"schema_version": 1, "value_order": "C", "arrays": arrays}


def read_fingerprint(path, expected_sha256=None):
    path = Path(path)
    if expected_sha256 and file_sha256(path) != expected_sha256:
        raise ValueError(f"Array fingerprint record changed: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema_version") != 1 or record.get("value_order") != "C" or not record.get("arrays"):
        raise ValueError(f"Unsupported array fingerprint: {path}")
    for name, value in record["arrays"].items():
        if (not isinstance(value.get("shape"), list) or not isinstance(value.get("dtype"), str)
                or len(value.get("sha256", "")) != 64):
            raise ValueError(f"Invalid array fingerprint entry: {name}")
    return record


def verify_arrays(fingerprint_path, rebuilt_path, expected_sha256=None):
    original = read_fingerprint(fingerprint_path, expected_sha256)
    rebuilt = array_fingerprint(rebuilt_path)
    if set(original["arrays"]) != set(rebuilt["arrays"]):
        raise ValueError("Rebuilt dataset has different array names")
    for name, expected in original["arrays"].items():
        if expected != rebuilt["arrays"][name]:
            raise ValueError(f"Rebuilt dataset differs in shape, dtype or exact values: {name}")
    return {"all_arrays_match": True, "comparison": "exact shape, dtype and C-order value SHA256",
            "array_count": len(rebuilt["arrays"])}
