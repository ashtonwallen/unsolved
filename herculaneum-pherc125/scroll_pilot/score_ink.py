"""Evaluate detector outputs on the same set of reviewed pixels."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import tifffile


def read_map(path):
    path = Path(path)
    if path.suffix.lower() in (".tiff", ".tif"):
        return tifffile.imread(path).squeeze()
    return np.load(path, allow_pickle=False).squeeze()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("valid", type=Path)
    parser.add_argument("predictions", metavar="NAME=PATH", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    labels = np.load(args.labels, allow_pickle=False) > 0
    valid = np.load(args.valid, allow_pickle=False) > 0
    if labels.shape != valid.shape:
        raise ValueError("The ink and review masks must have the same shape.")
    predictions = {}
    for entry in args.predictions:
        name, path = entry.split("=", 1)
        prediction = read_map(path)
        if prediction.shape != labels.shape:
            raise ValueError(f"{path} has shape {prediction.shape}, expected {labels.shape}.")
        predictions[name] = prediction
        valid &= np.isfinite(prediction)
    y = labels[valid]
    if np.unique(y).size != 2:
        raise ValueError("Scoring needs both ink and reviewed blank pixels.")
    results = {"pixels": int(y.size), "ink_pixels": int(y.sum()),
               "ink_fraction": float(y.mean()), "results": {}}
    for name, prediction in predictions.items():
        score = prediction[valid]
        results["results"][name] = {"average_precision": float(average_precision_score(y, score)),
                                    "roc_auc": float(roc_auc_score(y, score))}
    report = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
