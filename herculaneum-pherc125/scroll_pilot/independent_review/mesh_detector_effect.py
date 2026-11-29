"""Compare Reader V3 responses on four matched renders of the grid artifact."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from quantify_mesh_grid import HERE, WORK


def main():
    render = WORK / "scroll_target/interpolation/s7_dots"
    predictions = HERE.parent / "interpolation_predictions/s7_dots"
    facts = json.loads((render / "provenance.json").read_text())
    grid = json.loads((HERE / "mesh_grid_artifact.json").read_text())
    crop = tuple(slice(a - o, b - o) for (a, b), o in zip(grid["region_yx"], facts["crop_top_left_yx"]))
    treatments = (
        ("Original geometry", "original"),
        ("Cubic positions", "cubic_positions"),
        ("Cubic positions and normals", "smooth"),
        ("Gaussian-smoothed mesh", "gaussian"),
    )
    figure, panels = plt.subplots(3, 4, figsize=(9, 9.1), layout="constrained")
    figure.suptitle("PHerc. 125 · Mesh geometry and ink-detector response", x=0.02, ha="left", weight="bold",
                   fontsize=16)
    summary = {"region_yx": grid["region_yx"], "prediction_depth_offset_voxels": 0, "measurements": {}}
    for column, (label, key) in enumerate(treatments):
        raw = np.load(render / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        selected = raw[facts["depth_offsets_voxels"].index(-4)][crop]
        panels[0, column].imshow(selected, cmap="gray", vmin=45, vmax=145, interpolation="nearest")
        panels[0, column].set_title(f"{label}\nCT slice, −4 voxels", loc="left", fontsize=9)
        summary["measurements"][key] = {}
        for row, direction, postfix in ((1, "forward", ""), (2, "reverse", "_reverse")):
            window = tifffile.imread(predictions / f"reader-v3_{key}_+0{postfix}.tif").squeeze()
            data = window[crop]
            mean = float(data.mean())
            summary["measurements"][key][direction] = {
                "mean_detector_0_to_255": mean, "max_detector_0_to_255": int(data.max()),
                "fraction_at_or_above_125": float((data >= 125).mean()),
            }
            panels[row, column].imshow(data, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            panels[row, column].set_title(f"Reader V3 {direction}\nMean {mean:.1f}", loc="left", fontsize=9)
        for axis in panels[:, column]:
            axis.set_axis_off()
    figure.supxlabel("Detector maps share a 0–255 display scale. Mesh smoothing changes the sampled CT positions.",
                      fontsize=8)
    figure.savefig(HERE / "pherc125_mesh_detector_effect.png", dpi=150, facecolor="white")
    (HERE / "mesh_detector_effect.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
