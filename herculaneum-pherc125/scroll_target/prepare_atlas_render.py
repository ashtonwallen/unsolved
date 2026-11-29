"""Prepare a published native-resolution Atlas TIFF-XYZ surface volume."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
import zarr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        directory = Path(temporary)
        with tarfile.open(args.archive) as archive:
            archive.extractall(directory, filter="data")
        candidates = list(directory.rglob("*.zarr/0/.zarray"))
        if len(candidates) != 1:
            raise ValueError(f"Expected one native Zarr array; found {candidates}")
        path = candidates[0].parent
        surface = np.asarray(zarr.open_array(path, mode="r", zarr_format=2))
        if surface.ndim != 3 or surface.shape[0] not in (21, 31, 41) or surface.dtype != np.uint8:
            raise ValueError(f"Unexpected native surface stack: {surface.shape} {surface.dtype}")
        valid = (surface != 0).sum(axis=0) >= surface.shape[0] // 2
        args.output.mkdir(exist_ok=True, parents=True)
        np.save(args.output / "surface.npy", surface)
        np.save(args.output / "valid.npy", valid)
        with args.archive.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        facts = {"source": args.source, "archive_sha256": checksum, "shape": surface.shape,
                 "array_path": str(path.relative_to(directory)), "depth_offsets_voxels":
                 list(range(-(surface.shape[0] // 2), surface.shape[0] // 2 + 1)),
                 "valid_fraction": float(valid.mean())}
        (args.output / "provenance.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
        print(json.dumps(facts))


if __name__ == "__main__":
    main()
