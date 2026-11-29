"""Make a review figure on a single crop with shared display settings."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def trimmed(values, region):
    return np.asarray(values)[region]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--offsets", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"))
    parser.add_argument("images", metavar="LABEL=PATH", nargs="+")
    args = parser.parse_args()
    region = np.s_[...] if args.crop is None else np.s_[args.crop[0]:args.crop[1], args.crop[2]:args.crop[3]]
    panels = [(label, trimmed(np.load(path, allow_pickle=False).squeeze(), region))
              for label, path in (pair.split("=", 1) for pair in args.images)]
    finite = np.concatenate([array[np.isfinite(array)].ravel()[::4] for _, array in panels])
    vmin, vmax = np.percentile(finite, (3, 99))
    ratios = 1 if args.offsets else 0
    fig, ax = plt.subplots(1, len(panels) + ratios, figsize=(3.45 * (len(panels)+ratios), 3.95),
                           squeeze=False)
    axes = ax[0]
    fig.subplots_adjust(left=0.025, right=0.975, top=0.825, bottom=0.12, wspace=0.06)
    fig.text(0.025, 0.925, args.title, fontsize=15, color="#18232d", weight="bold")
    for axis, (label, array) in zip(axes, panels):
        axis.imshow(array, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        axis.set_title(label, loc="left", fontsize=10)
        axis.set_axis_off()
    if args.offsets:
        offsets = trimmed(np.load(args.offsets, allow_pickle=False)["local_offset"], region)
        plot = axes[-1].imshow(offsets, cmap="coolwarm", vmin=-2, vmax=2, interpolation="nearest")
        axes[-1].set_title("Estimated depth correction", loc="left", fontsize=10)
        axes[-1].set_axis_off()
        fig.colorbar(plot, ax=axes[-1], location="bottom", fraction=0.08, pad=0.025,
                     label="Voxels", ticks=[-2, -1, 0, 1, 2])
    if args.metrics:
        report = json.loads(args.metrics.read_text(encoding="utf-8"))
        items = [f"{name} {metrics['average_precision']:.3f}"
                 for name, metrics in report["results"].items()]
        line = "Average precision on reviewed pixels   " + "   |   ".join(items)
        fig.text(0.025, 0.045, line, fontsize=9, color="#4b5963")
    fig.savefig(args.output, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
