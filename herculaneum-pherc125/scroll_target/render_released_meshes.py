"""Render selected PHerc. 125 windings, with bounded m7 surface alignment."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from render_target import VOLUME, Volume, dense_geometry, load_mesh, render

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scroll_pilot"))
from align_predictions import SURFACE
from refine_surface import block_profiles, smooth_offsets, upsample_offsets


RELEASE = "66000516c97e043b696ce874f145e29638109c91"
MESH_ROOT = f"https://github.com/pscamillo/vesuvius-eligible-meshes/tree/{RELEASE}/meshes/PHerc0125"
STEP = 20
WIDTH = 2040
OVERLAP = 320
BLOCK = 24
CT_OFFSETS = np.arange(-18, 18, dtype=np.float32)
SURFACE_OFFSETS = np.arange(-6, 6.25, 0.5, dtype=np.float32)


def column_centers(first, last, scale):
    width = int(WIDTH * scale)
    advance = int((WIDTH - OVERLAP) * scale)
    if last - first + 1 <= width:
        return [(first + last) // 2]
    left = first + width // 2
    right = last - width // 2 + 1
    count = (right - left + advance - 1) // advance + 1
    return np.rint(np.linspace(left, right, count)).astype(int).tolist()


def correct_surface(guide, points, normals, valid):
    scores = render(guide, points, normals, valid, SURFACE_OFFSETS)
    profiles = block_profiles(scores, BLOCK) / 255
    penalty = 0.023 * np.abs(SURFACE_OFFSETS[:, None, None])
    shifts = smooth_offsets(SURFACE_OFFSETS, -profiles + penalty, smoothness=0.038)
    offsets = upsample_offsets(shifts, valid.shape, BLOCK)
    offsets[~valid] = 0
    after = np.take_along_axis(
        profiles, np.searchsorted(SURFACE_OFFSETS, shifts)[None, ...], axis=0
    )[0]
    before = profiles[len(profiles) // 2]
    metadata = {
        "mean_recto_support_before": float(before.mean()),
        "mean_recto_support_after": float(after.mean()),
        "fraction_moved_half_voxel": float((np.abs(offsets[valid]) >= 0.5).mean()),
        "offset_quantiles_voxels": np.percentile(offsets[valid], [5, 50, 95]).tolist(),
    }
    return offsets, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--center-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    volume = Volume(VOLUME, args.output.parent / "ct_chunks", workers=12)
    guide = Volume(SURFACE, args.output.parent / "recto_chunks", workers=8)
    for mesh in args.meshes:
        vertices, meta = load_mesh(mesh)
        scale = meta["scale"]
        if not np.allclose(scale, [1 / STEP, 1 / STEP]):
            raise ValueError(f"Unexpected mesh pitch for {mesh}: {scale}")
        iy, ix = np.nonzero(np.isfinite(vertices).all(axis=-1) & (vertices > 0).all(axis=-1))
        if not len(ix):
            continue
        height = (iy.max() - iy.min() + 1) * STEP
        width = min(WIDTH, (ix.max() - ix.min() + 1) * STEP)
        row = int((iy.min() + iy.max()) // 2)
        columns = column_centers(ix.min(), ix.max(), scale[0])
        if args.center_only:
            columns = [int((ix.min() + ix.max()) // 2)]
        for col in columns:
            folder = args.output / f"{mesh.stem}_r{row}c{col}"
            if (folder / "provenance.json").is_file():
                continue
            points, normals, valid = dense_geometry(vertices, (row, col), height, width, scale)
            if not valid.any():
                continue
            print(f"{folder.name}: {height}×{width}, {valid.mean():.1%} valid", flush=True)
            offsets, alignment = correct_surface(guide, points, normals, valid)
            adjusted = points + normals * offsets[..., None]
            original = render(volume, points, normals, valid, CT_OFFSETS)
            corrected = render(volume, adjusted, normals, valid, CT_OFFSETS)
            valid &= (np.count_nonzero(original, axis=0) >= 18)
            valid &= (np.count_nonzero(corrected, axis=0) >= 18)
            folder.mkdir(exist_ok=True)
            np.save(folder / "original.npy", original)
            np.save(folder / "corrected.npy", corrected)
            np.save(folder / "valid.npy", valid)
            np.save(folder / "offsets.npy", offsets)
            facts = {
                "source": VOLUME, "recto_prediction": SURFACE, "mesh": str(mesh),
                "mesh_release": f"{MESH_ROOT}/{mesh.name}", "shape": original.shape,
                "mesh_center_yx": [row, col], "mesh_scale": scale, "voxel_um": 9.362,
                "valid_fraction": float(valid.mean()), "depth_offsets_voxels": CT_OFFSETS.tolist(),
                "center_point_xyz": points[height // 2, width // 2, ::-1].tolist(),
                **alignment,
            }
            (folder / "provenance.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
            print(json.dumps(facts), flush=True)


if __name__ == "__main__":
    main()
