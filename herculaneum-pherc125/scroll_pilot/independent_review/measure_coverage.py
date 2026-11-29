"""Estimate the physical area covered on each released papyrus mesh."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import tifffile


def measure_mesh(mesh, windows):
    metadata = json.loads((mesh / "meta.json").read_text(encoding="utf-8-sig"))
    xyz = np.stack([tifffile.imread(mesh / f"{axis}.tif") for axis in "xyz"], axis=-1)
    pitch_x, pitch_y = np.rint(1 / np.array(metadata["scale"])).astype(int)
    if not np.allclose(metadata["scale"], [1 / pitch_x, 1 / pitch_y]):
        raise ValueError(f"{mesh} has a noninteger sampling pitch")
    pitch = np.array([pitch_y, pitch_x])
    bounds = (np.array(xyz.shape[:2]) - 1) * pitch
    covered = np.zeros(tuple(bounds), dtype=bool)
    for center, mask in windows:
        origin = np.rint(np.array(center) * pitch).astype(int) - np.array(mask.shape) // 2
        start = np.maximum(0, origin)
        finish = np.minimum(bounds, origin + mask.shape)
        if np.any(finish <= start):
            continue
        mesh_slice = tuple(slice(a, b) for a, b in zip(start, finish))
        mask_slice = tuple(slice(a, b) for a, b in zip(start - origin, finish - origin))
        covered[mesh_slice] |= mask[mask_slice]
    h, w = xyz.shape[0] - 1, xyz.shape[1] - 1
    fractions = covered.reshape(h, pitch_y, w, pitch_x).mean(axis=(1, 3))
    a, b, c, d = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, :-1], xyz[1:, 1:]
    triangles = 0.5 * (np.linalg.norm(np.cross(b - a, c - a), axis=-1)
                       + np.linalg.norm(np.cross(c - d, b - d), axis=-1))
    keep = np.logical_and.reduce([np.isfinite(p).all(axis=-1) & (p > 0).all(axis=-1) for p in (a, b, c, d)])
    return float(np.sum((triangles * fractions)[keep])), int(covered.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("--prediction-folder", type=Path)
    parser.add_argument("--require", action="append", default=[])
    parser.add_argument("--voxel-um", type=float, default=9.362)
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted(args.windows.glob("*/provenance.json")):
        if args.prediction_folder and any(
            not (args.prediction_folder / path.parent.name / name).exists() for name in args.require
        ):
            continue
        facts = json.loads(path.read_text())
        groups[Path(facts["mesh"])].append((facts["mesh_center_yx"], np.load(path.parent / "valid.npy")))
    rows = []
    factor = (args.voxel_um / 10000) ** 2
    for mesh, windows in groups.items():
        area, pixels = measure_mesh(mesh, windows)
        rows.append({"mesh": mesh.name, "windows": len(windows), "mesh_area_cm2": area * factor,
                     "projected_area_cm2": pixels * factor})
    print(json.dumps({"meshes": rows, "windows": sum(r["windows"] for r in rows),
                      "area_cm2_before_cross_mesh_overlap": sum(r["mesh_area_cm2"] for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
