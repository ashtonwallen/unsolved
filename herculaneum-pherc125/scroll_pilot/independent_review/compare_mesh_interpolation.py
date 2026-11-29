"""Measure what changes when the same CT crop is unrolled with smoother geometry."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from quantify_mesh_grid import DEPTH_OFFSETS, HERE, WORK, reliable_minima


def main():
    render = WORK / "scroll_target/interpolation/s7_dots"
    meta = json.loads((render / "provenance.json").read_text())
    artifact = json.loads((HERE / "mesh_grid_artifact.json").read_text())
    box = np.array(artifact["region_yx"])
    origin = np.array(meta["crop_top_left_yx"])
    spans = tuple(slice(lo - offset, hi - offset) for (lo, hi), offset in zip(box, origin))
    spacing, phase = (np.array(artifact[name]) for name in ("mesh_spacing_yx_pixels", "mesh_phase_yx_pixels"))
    treatments = (
        ("Original geometry", render / "original.npy"),
        ("Cubic position interpolation", render / "cubic_positions.npy"),
        ("Cubic positions and normals", render / "smooth.npy"),
        ("Gaussian-smoothed mesh", HERE / "gaussian_positions.npy"),
    )
    figure, axes = plt.subplots(2, 4, figsize=(10.6, 8.4), layout="constrained")
    figure.suptitle("PHerc. 125 · Changing the mesh interpolation", weight="bold", x=0.02, ha="left")
    gaussian = json.loads((HERE / "gaussian_positions_provenance.json").read_text())
    report = {"provenance": meta, "region_yx": box.tolist(), "rendering_methods": {},
              "gaussian_displacement_voxels_p50_p95_p99": gaussian["gaussian_position_displacement_voxels_p50_p95_p99"]}
    for column, (name, file) in enumerate(treatments):
        raw = np.load(file, mmap_mode="r", allow_pickle=False)
        summary = {}
        for row, depth in enumerate(DEPTH_OFFSETS):
            data = raw[meta["depth_offsets_voxels"].index(depth)]
            raw_float = data.astype(np.float32)
            contrast = gaussian_filter(raw_float, 10) - gaussian_filter(raw_float, 3)
            coordinates = np.array(artifact["depths"][str(depth)]["minima_yx"]) - origin
            fixed_contrast = contrast[tuple(coordinates.T)]
            minima = np.argwhere(reliable_minima(data)[spans]) + box[:, 0]
            deviations = (minima - phase + spacing / 2) % spacing - spacing / 2
            summary[depth] = {
                "median_contrast_at_original_dot_centers": float(np.median(fixed_contrast)),
                "redetected_dots": len(minima),
                "redetected_dots_within_3px_of_mesh_vertex": int((np.max(np.abs(deviations), axis=1) <= 3).sum()),
            }
            axis = axes[row, column]
            axis.imshow(data[spans], cmap="gray", vmin=45, vmax=145, interpolation="nearest")
            axis.set_title(f"{name}\n{depth:+} voxels · {np.median(fixed_contrast):.1f} gray levels", loc="left", fontsize=9)
            axis.set_axis_off()
        report["rendering_methods"][file.stem] = summary
    figure.supxlabel("Titles give median darkening at the original dot centers. "
                      "Gaussian smoothing moved the samples 1.1 voxels at the median and 7.1 at the 95th percentile.",
                      fontsize=8)
    figure.savefig(HERE / "pherc125_mesh_interpolation.png", dpi=155, facecolor="white")
    (HERE / "mesh_interpolation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["rendering_methods"], indent=2))


if __name__ == "__main__":
    main()
