"""Lay out detector maps side by side for conservative visual review."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from score_ink import read_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("images", nargs="+", metavar="NAME=PATH")
    parser.add_argument("--clip", nargs=2, type=float, default=(8, 99.5))
    parser.add_argument("--crop", nargs=4, type=int, metavar=("Y0", "Y1", "X0", "X1"))
    parser.add_argument("--flip-y", action="store_true", help="Display the verified reading orientation")
    arguments = parser.parse_args()
    pairs = [pair.split("=", 1) for pair in arguments.images]
    region = np.s_[...] if arguments.crop is None else np.s_[arguments.crop[0]:arguments.crop[1],
                                                             arguments.crop[2]:arguments.crop[3]]
    columns = min(4, len(pairs))
    rows = (len(pairs) + columns - 1) // columns
    fig, panels = plt.subplots(rows, columns, squeeze=False, figsize=(3.35 * columns, 3.35 * rows + 0.6))
    fig.subplots_adjust(left=0.026, bottom=0.08, right=0.974, top=0.86 if rows == 1 else 0.91,
                        wspace=0.06, hspace=0.18)
    fig.text(0.026, 0.96, arguments.title, fontsize=14, weight="bold", va="top")
    for axis, (name, path) in zip(panels.flat, pairs):
        array = read_map(path)[region]
        if arguments.flip_y:
            array = array[::-1]
        if array.dtype == bool:
            limits = (0, 1)
        else:
            limits = np.percentile(array[np.isfinite(array)], arguments.clip)
        axis.imshow(array, cmap="gray", interpolation="nearest", vmin=limits[0], vmax=limits[1])
        axis.set_title(name, fontsize=10, loc="left")
    for axis in panels.flat:
        axis.set_axis_off()
    fig.text(0.026, 0.026, "Each panel is contrast-stretched independently. Bright pixels are detector responses.",
             fontsize=8.5, color="#475569")
    fig.savefig(arguments.output, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
