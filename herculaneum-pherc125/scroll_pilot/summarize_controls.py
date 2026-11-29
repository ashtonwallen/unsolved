"""Score finished known-ink predictions and compare depth treatments."""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from score_ink import read_map


HERE = Path(__file__).resolve().parent
FIELDS = ["tile", "detector", "direction", "treatment", "reviewed_pixels", "ink_fraction", "average_precision", "roc_auc"]


def main():
    rows = []
    for target in sorted(HERE.glob("control_[0-9]*")):
        source = HERE.parent / "scroll_control" / target.name.replace("control_", "native_tile_")
        if not (source / "ink.npy").exists():
            continue
        label = np.load(source / "ink.npy", allow_pickle=False).astype(bool)
        valid = np.load(source / "valid.npy", allow_pickle=False).astype(bool)
        if (target / "offsets.npz").exists():
            valid &= np.load(target / "offsets.npz", allow_pickle=False)["valid"]
        valid[:32] = valid[-32:] = valid[:, :32] = valid[:, -32:] = False
        truth = label[valid]
        if not truth.any() or truth.all():
            continue
        for path in sorted(target.glob("*.tif")):
            model, treatment, *_ = path.stem.split("_")
            direction = "reverse" if path.stem.endswith("_reverse") else "forward"
            result = read_map(path)[valid]
            rows.append([target.name, model, direction, treatment, len(truth), truth.mean(),
                         average_precision_score(truth, result), roc_auc_score(truth, result)])
    with (HERE / "control_scores.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(len(rows), "control comparisons")


if __name__ == "__main__":
    main()
