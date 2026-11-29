"""Render nonredundant windows across the existing PHerc. 125 winding meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, uniform_filter

from render_target import VOLUME, Volume, dense_geometry, load_mesh, render


def choose_centers(vertices, size, scale, max_windows):
    valid = binary_erosion(np.isfinite(vertices).all(axis=-1) & (vertices > 0).all(axis=-1))
    coarse_size = tuple(int(size * pitch) for pitch in (scale[1], scale[0]))
    coverage = uniform_filter(valid.astype(np.float32), size=coarse_size, mode="constant")
    prioritize = coverage.copy()
    y, x = np.ogrid[:coverage.shape[0], :coverage.shape[1]]
    for _ in range(max_windows):
        index = np.unravel_index(np.argmax(prioritize), prioritize.shape)
        if prioritize[index] < 0.40:
            break
        yield index, float(coverage[index])
        # Keep a 25% overlap band to preserve text that spans a patch boundary.
        suppress = ((np.abs(y - index[0]) < coarse_size[0] * 0.75)
                    & (np.abs(x - index[1]) < coarse_size[1] * 0.75))
        prioritize[suppress] = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("meshes", type=Path, nargs="+")
    parser.add_argument("--window", type=int, default=1792)
    parser.add_argument("--per-mesh", type=int, default=7)
    options = parser.parse_args()
    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    volume = Volume(VOLUME, output.parent / "ct_chunks", workers=12)
    offsets = np.arange(-18, 18, dtype=np.float32)
    size = options.window
    for mesh in options.meshes:
        vertices, meta = load_mesh(mesh)
        for center, coverage in choose_centers(vertices, size, meta["scale"], options.per_mesh):
            name = f"{mesh.stem}_r{center[0]}c{center[1]}"
            folder = output / name
            folder.mkdir(exist_ok=True)
            if (folder / "provenance.json").exists():
                print(f"Already rendered {name}", flush=True)
                continue
            points, normals, valid = dense_geometry(vertices, center, size, size, meta["scale"])
            print(f"{name}: coverage estimate {coverage:.0%}; valid render {valid.mean():.0%}", flush=True)
            stack = render(volume, points, normals, valid, offsets)
            np.save(folder / "surface.npy", stack)
            np.save(folder / "valid.npy", valid & (np.count_nonzero(stack, axis=0) >= len(offsets) // 2))
            provenance = {"source": VOLUME, "mesh": str(mesh), "shape": stack.shape,
                          "mesh_center_yx": [int(i) for i in center], "depth_offsets_voxels": offsets.tolist(),
                          "voxel_um": 9.362, "valid_fraction": float(valid.mean()),
                          "center_point_xyz": points[size // 2, size // 2, ::-1].tolist()}
            (folder / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
