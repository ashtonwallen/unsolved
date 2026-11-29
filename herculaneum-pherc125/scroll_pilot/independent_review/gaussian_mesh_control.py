"""Re-render the same CT crop after smoothing the coarse mesh coordinates."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter


HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
TARGET = WORK / "scroll_target"
sys.path.insert(0, str(TARGET))
from render_target import Volume, dense_geometry, load_mesh, render


def smooth_mesh(coordinates, sigma):
    mesh_valid = (coordinates > 0).all(axis=-1)
    weights = gaussian_filter(mesh_valid.astype(np.float32), sigma)
    smoothed = np.stack([
        gaussian_filter(coordinates[..., axis] * mesh_valid, sigma) / np.maximum(weights, 1e-6)
        for axis in range(3)
    ], axis=-1)
    smoothed[~mesh_valid] = coordinates[~mesh_valid]
    return smoothed


def main():
    reference = TARGET / "interpolation/s7_dots"
    meta = json.loads((reference / "provenance.json").read_text())
    coordinates, mesh = load_mesh(WORK.parent / meta["source_mesh"])
    depth, height, width = meta["shape"]
    center = meta["mesh_center_yx"]
    points, _, valid = dense_geometry(coordinates, center, height, width, mesh["scale"])
    sigma = 0.65
    smoothed = smooth_mesh(coordinates, sigma)
    adapted, normals, adapted_valid = dense_geometry(smoothed, center, height, width, mesh["scale"])
    valid &= adapted_valid
    offsets = np.array(meta["depth_offsets_voxels"], dtype=np.float32)
    if depth != len(offsets):
        raise ValueError("Unexpected depth-offset count")
    volume = Volume(meta["source"], TARGET / "ct_chunks", workers=4)
    stack = render(volume, adapted, normals, valid, offsets)
    np.save(HERE / "gaussian_positions.npy", stack)
    adjustment = np.linalg.norm(adapted - points, axis=-1)[valid]
    report = {
        **meta, "coarse_mesh_gaussian_sigma_vertices": sigma, "gaussian_valid_fraction": float(valid.mean()),
        "gaussian_position_displacement_voxels_p50_p95_p99": np.percentile(adjustment, [50, 95, 99]).tolist(),
    }
    (HERE / "gaussian_positions_provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
