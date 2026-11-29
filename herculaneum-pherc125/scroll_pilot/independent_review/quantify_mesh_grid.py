"""Check whether circular CT minima fall on the flattening mesh lattice."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
WINDOW = WORK / "scroll_target/search_windows/PHerc0125_v3_s7_r114c114"
ROI = np.s_[1390:1609, 939:1065]
DEPTH_OFFSETS = (-4, 4)


def reliable_minima(image):
    raw = image.astype(np.float32)
    center_contrast = gaussian_filter(raw, 10) - gaussian_filter(raw, 3)
    return ((center_contrast == maximum_filter(center_contrast, 13))
            & (center_contrast > 7)
            & (gaussian_filter(raw, 12) > 89)
            & (raw > 30))


def main():
    native = np.load(WINDOW / "surface.npy", mmap_mode="r", allow_pickle=False)
    facts = json.loads((WINDOW / "provenance.json").read_text())
    mesh_facts = json.loads((WORK.parent / facts["mesh"] / "meta.json").read_text(encoding="utf-8-sig"))
    spacing = np.rint(1 / np.array(mesh_facts["scale"][::-1])).astype(int)
    expected = np.asarray(native.shape[1:]) // 2 % spacing
    origin = np.array([axis.start for axis in ROI])
    phase_display = []
    report = {"window": WINDOW.name, "region_yx": [[axis.start, axis.stop] for axis in ROI],
              "mesh_spacing_yx_pixels": spacing.tolist(), "mesh_phase_yx_pixels": expected.tolist(), "depths": {}}
    figure, axes = plt.subplots(1, 3, figsize=(10, 4.5), layout="constrained", width_ratios=[0.85, 0.85, 1])
    figure.suptitle("PHerc. 125 · Repeated marks on the flattening grid", weight="bold", x=0.02, ha="left")
    for axis, depth, color in zip(axes, DEPTH_OFFSETS, ("#db8d43", "#458abb")):
        image = native[len(native) // 2 + depth]
        minima = np.argwhere(reliable_minima(image)[ROI]) + origin
        phases = np.mean(np.exp(2j * np.pi * minima / spacing), axis=0)
        deviations = (minima - expected + spacing / 2) % spacing - spacing / 2
        report["depths"][depth] = {
            "minima_yx": minima.tolist(),
            "mean_phase_yx": np.mod(np.angle(phases) * spacing / (2 * np.pi), spacing).tolist(),
            "phase_concentration_yx": np.abs(phases).tolist(),
            "minima_within_3_pixels_of_vertex": int((np.max(np.abs(deviations), axis=1) <= 3).sum()),
        }
        box = image[ROI]
        x_range = np.arange(ROI[1].start, ROI[1].stop)
        y_range = np.arange(ROI[0].start, ROI[0].stop)
        axis.imshow(box, cmap="gray", vmin=45, vmax=145, interpolation="nearest",
                    extent=(x_range[0] - 0.5, x_range[-1] + 0.5, y_range[-1] + 0.5, y_range[0] - 0.5))
        axis.set_xticks(x_range[x_range % spacing[1] == expected[1]], labels=[])
        axis.set_yticks(y_range[y_range % spacing[0] == expected[0]], labels=[])
        axis.tick_params(length=0)
        axis.grid(color="#d8e5e9", alpha=0.45, linewidth=0.6)
        axis.scatter(minima[:, 1], minima[:, 0], marker="+", color=color, s=24, alpha=0.85)
        axis.set_title(f"CT offset {depth:+} voxels", loc="left", fontsize=10)
        phase_display.append((depth, color, deviations))
    for depth, color, offsets in phase_display:
        axes[-1].scatter(offsets[:, 1], offsets[:, 0], color=color, label=f"{depth:+} voxels", s=28, alpha=0.65)
    axes[-1].scatter([0], [0], edgecolor="black", facecolor="none", s=115, label="Mesh vertex")
    axes[-1].set(xlim=(-10, 10), ylim=(10, -10), xlabel="Column offset from vertex (pixels)",
                 ylabel="Row offset from vertex (pixels)", title="Phase within a 20-pixel grid cell")
    axes[-1].set_aspect("equal")
    axes[-1].grid(alpha=0.2)
    axes[-1].legend(loc="lower right", frameon=False, fontsize=8)
    figure.savefig(HERE / "pherc125_mesh_grid_artifact.png", dpi=160, facecolor="white")
    (HERE / "mesh_grid_artifact.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
