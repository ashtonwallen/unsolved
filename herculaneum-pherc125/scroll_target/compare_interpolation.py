"""Test whether smooth mesh interpolation suppresses a 20-pixel render pattern."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates

from render_target import VOLUME, Volume, dense_geometry, load_mesh, render


def smooth_geometry(vertices, center, size, scale):
    supported = np.isfinite(vertices).all(axis=-1) & (vertices > 0).all(axis=-1)
    _, nearest = distance_transform_edt(~supported, return_indices=True)
    filled = vertices[nearest[0], nearest[1]]
    y = (np.arange(size, dtype=np.float32) - size // 2) * scale[1] + center[0]
    x = (np.arange(size, dtype=np.float32) - size // 2) * scale[0] + center[1]
    pixels = np.asarray(np.meshgrid(y, x, indexing="ij"))
    inner = binary_erosion(supported, iterations=2)
    valid = map_coordinates(inner.astype(np.float32), pixels, order=1) > 0.999
    points = np.stack([map_coordinates(filled[..., d], pixels, order=3, mode="nearest")
                       for d in range(3)], axis=-1)
    dv, du = np.gradient(points, axis=(0, 1))
    normals = np.cross(dv, du)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals /= np.maximum(lengths, 1e-7)
    valid &= lengths[..., 0] > 0.1
    valid[:2] = valid[-2:] = valid[:, :2] = valid[:, -2:] = False
    return points, normals, valid


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("window", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--crop-top-left", nargs=2, type=int, required=True)
    cli.add_argument("--size", type=int, default=384)
    args = cli.parse_args()
    window, output = args.window, args.output
    output.mkdir(exist_ok=True, parents=True)
    origin_y, origin_x = args.crop_top_left
    size = args.size
    source = json.loads((window / "provenance.json").read_text(encoding="utf-8"))
    mesh = Path(source["mesh"])
    vertices, metadata = load_mesh(mesh)
    scale = metadata["scale"]
    stored = np.load(window / "surface.npy", mmap_mode="r", allow_pickle=False)
    region = np.s_[origin_y:origin_y+size, origin_x:origin_x+size]
    center = (source["mesh_center_yx"][0] + (origin_y + size//2 - stored.shape[1]//2) * scale[1],
              source["mesh_center_yx"][1] + (origin_x + size//2 - stored.shape[2]//2) * scale[0])
    depths = np.asarray(source["depth_offsets_voxels"], dtype=np.float32)
    volume = Volume(VOLUME, window.parent.parent / "ct_chunks", workers=8)
    points, normals, valid = dense_geometry(vertices, center, size, size, scale)
    smooth_points, smooth_normals, smooth_valid = smooth_geometry(vertices, center, size, scale)
    valid &= smooth_valid
    if not valid.any():
        raise ValueError("The crop has no shared valid area.")
    baseline = render(volume, points, normals, valid, depths)
    cubic_positions = render(volume, smooth_points, normals, valid, depths)
    smooth = render(volume, smooth_points, smooth_normals, valid, depths)
    for name, data in (("original", baseline), ("cubic_positions", cubic_positions), ("smooth", smooth)):
        np.save(output / f"{name}.npy", data)
    np.save(output / "valid.npy", valid)
    difference = baseline[:, valid].astype(np.float32) - stored[(slice(None), *region)][:, valid]
    metadata = {
        "source_window": str(window), "source_mesh": str(mesh), "source": VOLUME,
        "crop_top_left_yx": [origin_y, origin_x], "shape": baseline.shape,
        "mesh_center_yx": center, "mesh_scale": scale, "depth_offsets_voxels": depths.tolist(),
        "valid_fraction": float(valid.mean()),
        "baseline_reproduction_mae_gray_levels": float(np.abs(difference).mean()),
        "cubic_position_displacement_voxels_p50_p95_p99": np.percentile(
            np.linalg.norm((smooth_points - points)[valid], axis=1), [50, 95, 99]).tolist(),
        "normal_dot_product_p05_p50": np.percentile(
            np.einsum("ij,ij->i", normals[valid], smooth_normals[valid]), [5, 50]).tolist(),
    }
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
