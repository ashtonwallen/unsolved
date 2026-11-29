"""Nudge a PHerc. 125 render towards the released recto-surface prediction."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from refine_surface import block_profiles, resample_depth, smooth_offsets, upsample_offsets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scroll_target"))
from render_target import Volume, render  # noqa: E402


SURFACE = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/"
           "representations/predictions/surfaces/"
           "20250821151825-surface-20260413222639-surface-m7-L0-th0.2.zarr/0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Folder with raw render, mesh geometry and mask")
    parser.add_argument("output", type=Path)
    parser.add_argument("--radius", type=int, default=3)
    parser.add_argument("--block", type=int, default=24)
    arguments = parser.parse_args()
    source, output = arguments.source, arguments.output
    output.mkdir(parents=True, exist_ok=True)
    raw = np.load(source / "surface_full.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(source / "valid.npy", allow_pickle=False)
    geometry = np.load(source / "geometry.npz", allow_pickle=False)
    positions, normals = geometry["points_zyx"], geometry["normals_zyx"]
    choices = np.arange(-arguments.radius, arguments.radius + 0.5, 0.5, dtype=np.float32)
    cached = output / "recto_scores.npy"
    if cached.exists():
        scores = np.load(cached, allow_pickle=False)
        if scores.shape != (len(choices), *valid.shape):
            raise ValueError("Cached recto score stack has different orientation or radius. Use a fresh output folder.")
    else:
        server = Volume(SURFACE, output.parent / "recto_chunk_cache", workers=8)
        scores = render(server, positions, normals, valid, choices)
        np.save(cached, scores)
    profiles = block_profiles(scores, arguments.block) / 255.0
    # Retain the original winding wherever the predictor offers weak or ambiguous evidence.
    costs = -profiles + 0.035 * np.abs(choices[:, None, None])
    corrections = smooth_offsets(choices, costs, smoothness=0.055)
    offsets = upsample_offsets(corrections, valid.shape, arguments.block)
    offsets[~valid] = 0
    center = raw.shape[0] // 2
    shifted = resample_depth(raw[center-18:center+18], offsets)
    np.save(output / "corrected28.npy", shifted[4:32])
    np.save(output / "offsets.npy", offsets)
    baseline = profiles[len(choices) // 2]
    selected = np.take_along_axis(profiles, np.argmin(abs(choices[:, None, None] - corrections), axis=0)[None], axis=0)[0]
    report = {"mesh": str(source), "recto_prediction": SURFACE,
              "mean_recto_score_at_original_mesh": float(baseline.mean()),
              "mean_recto_score_at_corrected_mesh": float(selected.mean()),
              "fraction_moved_at_least_half_a_voxel": float((np.abs(offsets[valid]) >= 0.5).mean()),
              "offset_quantiles_voxels": np.percentile(offsets[valid], [0, 10, 50, 90, 100]).tolist()}
    (output / "alignment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
