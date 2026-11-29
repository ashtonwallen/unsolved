"""Compare Reader V3 outputs from registered renders of identical source material."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from score_ink import read_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    parser.add_argument("valid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    valid = np.load(args.valid, allow_pickle=False)
    valid[:24] = valid[-24:] = valid[:, :24] = valid[:, -24:] = False
    variants = (("Original mesh", "original"), ("Cubic positions", "cubic_positions"),
                ("Cubic positions and normals", "smooth"), ("Gaussian-smoothed mesh", "gaussian"))
    figure, axes = plt.subplots(2, 4, figsize=(12.5, 6.8))
    data = {}
    for row, (direction, suffix) in enumerate((("Forward", ""), ("Reverse", "_reverse"))):
        maps = [read_map(args.maps / f"reader-v3_{name}_+0{suffix}.tif")
                for _, name in variants]
        values = [image[valid].astype(np.float32) / 255 for image in maps]
        limits = np.percentile(np.concatenate(values), [2, 99.5])
        baseline = values[0]
        high_base = baseline >= np.percentile(baseline, 95)
        data[direction.lower()] = {}
        for axis, (title, name), image, response in zip(axes[row], variants, maps, values, strict=True):
            high = response >= np.percentile(response, 95)
            data[direction.lower()][name] = {
                "response_pearson_correlation_vs_original": float(np.corrcoef(baseline, response)[0, 1]),
                "top_five_percent_intersection_over_union": float((high & high_base).sum() / (high | high_base).sum()),
                "response_mean_absolute_change": float(np.mean(np.abs(baseline - response))),
            }
            axis.imshow(image / 255, cmap="gray", vmin=limits[0], vmax=limits[1])
            axis.set_title(title, loc="left", fontsize=9)
            axis.set_axis_off()
        axes[row, 0].text(-0.039, 0.5, direction, rotation=90, transform=axes[row, 0].transAxes,
                          weight="bold", ha="right", va="center", size=10)
    figure.subplots_adjust(left=0.065, right=0.98, top=0.88, bottom=0.08, wspace=0.08, hspace=0.19)
    figure.suptitle("PHerc. 125 · Reader V3 response before and after rerendering", x=0.066,
                    ha="left", weight="bold", fontsize=15)
    figure.text(0.067, 0.029, "The eight predictions use the same crop. Contrast is fixed within each row.", size=9)
    figure.savefig(args.output.with_suffix(".png"), dpi=155, facecolor="white")
    args.output.with_suffix(".json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
