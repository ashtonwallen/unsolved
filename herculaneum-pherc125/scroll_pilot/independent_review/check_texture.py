"""Score simple CT texture measurements on labeled ink controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import correlate1d, uniform_filter
from sklearn.metrics import average_precision_score, roc_auc_score


PILOT = Path(__file__).resolve().parents[1]
WORK = PILOT.parent


def texture_features(stack):
    # The middle nine planes are a fixed depth band, independent of the labels.
    center = stack.shape[0] // 2
    core = stack[center - 4:center + 5].astype(np.float32)
    axial_weight = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2)
    axial_weight /= axial_weight.sum()
    scales = (1, 21, 21)
    project = lambda values: np.tensordot(axial_weight, values, axes=1)
    mean = uniform_filter(core, scales)
    variance = uniform_filter(core**2, scales) - mean**2
    yield "mean_brightness", project(mean)
    yield "local_variance", project(variance)
    yield "depth_variation", uniform_filter(np.ptp(core, axis=0), 21)
    for label, coefficients in (
        ("edge", [-1, -2, 0, 2, 1]),
        ("spot", [-1, 0, 2, 0, -1]),
    ):
        horizontal = correlate1d(core, coefficients, axis=2)
        vertical = correlate1d(core, coefficients, axis=1)
        yield f"{label}_energy", project(uniform_filter(horizontal**2 + vertical**2, scales))
    for axis, name in ((1, "row"), (2, "column")):
        centered = core - mean
        neighbor = np.roll(centered, 3, axis=axis)
        cross_product = uniform_filter(centered * neighbor, scales)
        yield f"{name}_autocorrelation", project(cross_product / np.maximum(variance, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    baseline = WORK / "scroll_baseline"
    controls = WORK / "scroll_control"
    sets = [("w035_training", baseline / "w035_ink_rich.npy", baseline / "w035_ink_rich_labels_2d.npy",
             baseline / "w035_ink_rich_supervision_2d.npy")]
    for name in ("official_w00_holdout", "native_tile_00", "native_tile_01", "native_tile_03", "native_tile_04"):
        source = controls / name
        sets.append((name, source / "ct.npy", source / "ink.npy", source / "valid.npy"))

    results = {}
    polarity = {}
    for name, ct, ink, supervision in sets:
        stack = np.load(ct, mmap_mode="r", allow_pickle=False)
        valid = np.load(supervision, allow_pickle=False).astype(bool)
        valid[:32] = valid[-32:] = valid[:, :32] = valid[:, -32:] = False
        truth = np.load(ink, allow_pickle=False)[valid] > 0
        results[name] = {"ink_fraction": truth.mean(), "features": {}}
        for key, image in texture_features(stack):
            value = image[valid]
            if not polarity.get(key):
                polarity[key] = 1 if roc_auc_score(truth, value) >= 0.5 else -1
            score = polarity[key] * value
            results[name]["features"][key] = {
                "average_precision": average_precision_score(truth, score), "roc_auc": roc_auc_score(truth, score)
            }
    print(json.dumps({"training_polarity": polarity, "controls": results}, indent=2))


if __name__ == "__main__":
    main()
