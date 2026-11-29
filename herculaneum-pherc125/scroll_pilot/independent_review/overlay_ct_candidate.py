"""Compare detector peaks with the CT at the same positions and nearby depths."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--box", required=True, type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"))
    parser.add_argument("--title", required=True)
    parser.add_argument("--threshold", type=float, default=0.66)
    args = parser.parse_args()
    y0, y1, x0, x1 = args.box
    crop = np.s_[y0:y1, x0:x1]
    valid = np.load(args.source / "valid.npy", mmap_mode="r")[crop].astype(bool)
    raw = np.load(args.source / "original.npy", mmap_mode="r")
    maps = []
    for postfix in ("", "_reverse"):
        image = tifffile.imread(args.predictions / f"reader-v3_original_+0{postfix}.tif")[crop]
        low, high = np.percentile(image[valid], (50, 99.5))
        maps.append(np.clip((image.astype(np.float32) - low) / max(high - low, 1), 0, 1) * valid)
    colors = ("#eb922e", "#69c9e3")
    labels = ("Reader V3 forward", "Reader V3 reverse")
    figure, panels = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    figure.suptitle(args.title, x=0.023, ha="left", weight="bold", fontsize=15)
    for axis, offset in zip(panels[0], (-4, 0, 4)):
        image = raw[raw.shape[0]//2 + offset][crop].astype(np.float32)
        image -= gaussian_filter(image, 12)
        low, high = np.percentile(image[valid], (1, 99))
        axis.imshow(np.where(valid, image, np.nan), cmap="gray", vmin=low, vmax=high, interpolation="nearest")
        for predicted, color in zip(maps, colors):
            axis.contour(predicted, levels=[args.threshold], colors=[color], linewidths=0.9)
        axis.set_title(f"CT offset {offset:+} voxels", loc="left", fontsize=10)
    for axis, response, label in zip(panels[1], [*maps, np.sqrt(maps[0] * maps[1])],
                                     [*labels, "Both orientations overlap"]):
        axis.imshow(response, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(label, loc="left", fontsize=10)
    for axis in panels.flat:
        axis.set_axis_off()
    figure.legend(handles=[Line2D([0], [0], color=c, lw=2, label=label) for c, label in zip(colors, labels)],
                  loc="lower center", bbox_to_anchor=(0.5, 0.012), ncols=2, frameon=False, fontsize=9)
    figure.set_layout_engine("constrained", rect=(0, 0.055, 1, 0.945))
    figure.savefig(args.output, dpi=155, facecolor="white")
    print(args.box, flush=True)


if __name__ == "__main__":
    main()
