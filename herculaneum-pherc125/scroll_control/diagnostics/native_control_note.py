"""Compare seed42 predictions after known simulated depth errors on native scans."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import tifffile


HERE = Path(__file__).resolve().parent
TILE_IDS = (0, 1, 3, 4)


def main():
    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.85, bottom=0.12, hspace=0.22, wspace=0.035)
    fig.text(0.04, 0.96, "PHerc. 841 · Native 9.366 µm held-out controls", size=15, weight="bold", va="top")
    for tile_id in TILE_IDS:
        name = f"{tile_id:02d}"
        data = HERE.parent / f"native_tile_{name}"
        preds = HERE.parents[1] / "scroll_pilot" / f"control_{name}"
        ink = np.load(data / "ink.npy").astype(bool)
        valid = np.load(data / "valid.npy").astype(bool)
        valid &= np.load(preds / "offsets.npz")["valid"]
        valid[:32] = valid[-32:] = valid[:, :32] = valid[:, -32:] = False
        geometry = json.loads((preds / "metrics.json").read_text(encoding="utf-8"))
        forward_images = {}
        for flavor in ("original", "shifted", "local"):
            for direction in ("forward", "reverse"):
                suffix = "_reverse" if direction == "reverse" else ""
                path = preds / f"seed42_{flavor}_+0{suffix}.tif"
                if not path.exists():
                    continue
                image = tifffile.imread(path)
                score = average_precision_score(ink[valid], image[valid])
                auc = roc_auc_score(ink[valid], image[valid])
                rows.append(
                    [tile_id, flavor, direction, int(valid.sum()), float(ink[valid].mean()), score, auc,
                     geometry["no correction"]["rms"], geometry["local correction"]["rms"]]
                )
                if direction == "forward":
                    forward_images[flavor] = image, score
        if tile_id in (0, 3):
            panel = axes[(0, 3).index(tile_id)]
            ct = np.load(data / "ct.npy", mmap_mode="r")
            actual_label = np.load(data / "valid.npy").astype(bool)
            mask = np.where(actual_label, ink, 0.35)
            col_titles = [f"Tile {name} · central CT", "Reviewed ink mask",
                          "Original", "Simulated shift", "After correction"]
            content = [ct[len(ct) // 2], mask]
            vmax = [float(np.percentile(content[0], 99)), 1]
            vmin = [float(np.percentile(content[0], 5)), 0]
            upper = max(float(np.percentile(a, 99)) for a, _ in forward_images.values())
            for i, flavor in enumerate(("original", "shifted", "local"), 2):
                image, score = forward_images[flavor]
                content.append(image)
                vmax.append(upper)
                vmin.append(0)
                col_titles[i] += f" · AP {score:.2f}"
            for ax, values, title, lower, upper in zip(panel, content, col_titles, vmin, vmax, strict=True):
                ax.imshow(values, cmap="gray", vmin=lower, vmax=upper, interpolation="nearest")
                ax.set_title(title, loc="left", size=9.5)
                ax.axis("off")
    fig.text(0.04, 0.045, "White on the reviewed mask is ink. Gray is unlabelled. AP is average precision on the common evaluated pixels.",
             size=8.5, color="#475569")
    fig.savefig(HERE / "pherc841_native_control.png", dpi=160)
    with (HERE / "native_shift_scores.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["tile", "treatment", "direction", "reviewed_pixels", "ink_prevalence",
                         "average_precision", "roc_auc", "injected_rms_voxels", "corrected_rms_voxels"])
        writer.writerows(rows)
    print(f"Scored {len(rows)} maps")


if __name__ == "__main__":
    main()
