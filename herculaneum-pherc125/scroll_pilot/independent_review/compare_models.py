"""Review a flattened CT region against multiple independent detector outputs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, uniform_filter

from check_strokes import candidate_centers, load_group


def draw(columns, candidates, size, output, title):
    rows = len(candidates) + 1
    figure, axes = plt.subplots(rows, len(columns), figsize=(2.46 * len(columns), 2.3 * rows),
                               squeeze=False, layout="constrained")
    figure.suptitle(title, weight="bold", x=0.022, ha="left", fontsize=15)
    delta = size // 2
    for column, (label, data, cmap, limits) in enumerate(columns):
        for index, axis in enumerate(axes[:, column]):
            region = np.s_[...]
            if index:
                y, x = candidates[index - 1]
                region = np.s_[y-delta:y+delta, x-delta:x+delta]
            axis.imshow(data[region], cmap=cmap, vmin=limits[0], vmax=limits[1], interpolation="nearest")
            if not index:
                axis.set_title(label, loc="left", fontsize=10)
                for i, (y, x) in enumerate(candidates, start=1):
                    axis.add_patch(Rectangle((x-delta, y-delta), size, size, edgecolor="#f5b462",
                                             facecolor="none", linewidth=0.8))
                    axis.text(x-delta, y-delta-14, str(i), color="#f5b462", fontsize=8)
            elif not column:
                axis.set_title(f"{index} · (row {y}, column {x})", loc="left", fontsize=8)
            axis.set_axis_off()
    figure.supxlabel("Bright detector responses are normalized separately. Gold boxes identify the zoomed regions.",
                      fontsize=8)
    figure.savefig(output, dpi=145, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+", metavar="NAME=MAP[,MAP...]")
    parser.add_argument("--title", required=True)
    parser.add_argument("--stack-name", default="surface.npy")
    parser.add_argument("--size", type=int, default=456)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--crop-min-valid", type=float, default=0.0)
    parser.add_argument("--point", type=int, nargs=2, action="append", metavar=("ROW", "COL"))
    args = parser.parse_args()

    valid = binary_erosion(np.load(args.source / "valid.npy", allow_pickle=False), iterations=16)
    surface = np.load(args.source / args.stack_name, mmap_mode="r", allow_pickle=False)
    midpoint = surface.shape[0] // 2
    ct = np.median(surface[midpoint - 2:midpoint + 3], axis=0).astype(np.float32)
    ct -= gaussian_filter(ct, 12)
    ct[~valid] = np.nan
    columns = [("CT around nominal depth", ct, "gray", np.nanpercentile(ct, (1, 99)))]
    normalized = []
    for entry in args.models:
        name, paths = entry.split("=", 1)
        maps = load_group([Path(p) for p in paths.split(",")], valid)
        consensus = np.median(maps, axis=0)
        consensus[~valid] = 0
        columns.append((name, consensus, "gray", (0, 1)))
        normalized.append(consensus)
    combined = np.power(np.prod(normalized, axis=0), 1.0 / len(normalized))
    columns.append(("Joint high response", combined, "gray", (0, 1)))
    per_crop_valid = uniform_filter(valid.astype(np.float32), size=args.size, mode="constant")
    priority_mask = valid & (per_crop_valid >= args.crop_min_valid)
    candidates = args.point or list(candidate_centers(combined, priority_mask, args.size, args.count))
    print([(int(y), int(x)) for y, x in candidates], flush=True)
    draw(columns, candidates, args.size, args.output, args.title)


if __name__ == "__main__":
    main()
