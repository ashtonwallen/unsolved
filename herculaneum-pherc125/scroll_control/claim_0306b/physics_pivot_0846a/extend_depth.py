"""Extend the exact native 846A patch to symmetric 65-plane coverage."""

import hashlib
import json
from pathlib import Path

import numpy as np

from preview import HERE, HI
from trace_patch import Volume, needed_chunks, render


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    source = HERE / "native_patch"
    output = HERE / "native_patch_depth65"
    output.mkdir(exist_ok=True)
    original = np.load(source / "ct.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(source / "valid.npy", allow_pickle=False)
    with np.load(source / "surface_geometry.npz", allow_pickle=False) as geom:
        points = geom["points_zyx"]
        normals = geom["normals_zyx"]
    facts = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    if original.shape[0] != 41 or facts["normal_offsets"] != list(range(-20, 21)):
        raise ValueError("Expected a source stack with offsets -20 through +20")

    offsets = np.arange(-32, 33, dtype=np.float32)
    extended_only = offsets[np.abs(offsets) > 20]
    keys = needed_chunks(points, normals, valid, 128, max_offset=32)
    expected = ["/".join(map(str, key)) for key in keys]
    cache = HERE / "native_chunks"
    additional = [key for key in expected if not (cache / key.replace("/", "_")).exists()]
    print(f"Extending around the same native surface; {len(additional)} new chunks of {len(expected)}", flush=True)
    if len(additional) * 128 ** 3 > 75 * (1024 ** 2):
        raise ValueError("Additional CT download would exceed the sparse-probe allowance")
    reader = Volume(HI + "/0", cache, workers=12)
    wings = render(reader, points, normals, valid, extended_only)
    extended = np.concatenate((wings[:12], original, wings[12:]), axis=0)
    np.save(output / "ct.npy", extended)
    np.save(output / "valid.npy", valid)
    verified = np.load(output / "ct.npy", mmap_mode="r", allow_pickle=False)
    if not np.array_equal(verified[12:53], original):
        raise ValueError("Central depth planes changed")
    facts.update({
        "shape_zyx": extended.shape,
        "normal_offsets": offsets.tolist(),
        "native_ct_chunk_keys": expected,
        "additional_chunk_keys": additional,
        "estimated_native_ct_payload_bytes": len(expected) * 128 ** 3,
        "added_ct_payload_bytes": len(additional) * 128 ** 3,
        "native_ct_chunks_fetched": sum((cache / key.replace("/", "_")).is_file() for key in expected),
        "source_41_layer_ct_sha256": sha(source / "ct.npy"),
        "surface_geometry_file": "../native_patch/surface_geometry.npz",
        "surface_geometry_sha256": sha(source / "surface_geometry.npz"),
        "ct_sha256": sha(output / "ct.npy"),
        "ct_overlap_exact": True,
    })
    (output / "provenance.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {extended.shape} with unchanged central 41 planes")


if __name__ == "__main__":
    main()
