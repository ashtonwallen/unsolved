"""Check whether raw surface textures can support the published ink-map triage."""

import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from sklearn.metrics import average_precision_score, roc_auc_score

from prepare_crop import HERE


os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(HERE / "upstream_reference"))
from stroke_feats import shape_horiz, texture_energy


def blur(plane, sigma):
    return cv2.GaussianBlur(plane, (0, 0), sigma)


def texture_map(plane, um):
    px = 1000 / um
    trend = blur(plane, 0.8 * px)
    residual = plane - trend
    band = residual - blur(residual, 0.075 * px)
    return np.sqrt(blur(band ** 2, 0.20 * px)) / np.maximum(trend, 20)


def maps(stack, um):
    mid = stack.shape[0] // 2
    center = stack[mid - 1:mid + 2].mean(axis=0, dtype=np.float32)
    lo = stack[mid - 5:mid - 2].mean(axis=0, dtype=np.float32)
    hi = stack[mid + 3:mid + 6].mean(axis=0, dtype=np.float32)
    decoy = stack[mid - 12:mid - 9].mean(axis=0, dtype=np.float32)
    px = 1000 / um
    contrast = (blur(center, 0.03 * px) - blur(center, 0.90 * px))
    curvature = blur(center - (lo + hi) / 2, 0.03 * px)
    return center, {
        "texture_energy_local": texture_map(center, um),
        "texture_energy_off_surface": texture_map(decoy, um),
        "center_bright_residual": contrast,
        "center_dark_residual": -contrast,
        "normal_curvature_bright": curvature,
        "normal_curvature_dark": -curvature,
    }


def compare_with_trace(response, truth, judged):
    truth = truth[judged]
    observed = response[judged]
    # These displacements retain fibre texture while changing its position relative to the human trace.
    control = [
        average_precision_score(truth[::4], np.roll(response, (dy, dx), axis=(0, 1))[judged][::4])
        for dy, dx in ((128, 0), (0, 128), (-128, 0), (0, -128),
                       (256, 0), (0, 256), (-256, 0), (0, -256),
                       (192, 192), (-192, 192), (192, -192), (-192, -192))
    ]
    return {
        "ap": float(average_precision_score(truth, observed)),
        "auc": float(roc_auc_score(truth, observed)),
        "ap_shifted_null_median": float(np.median(control)),
        "ap_shifted_null_max": float(np.max(control)),
    }


def inspect(stack_path, valid_path, um, name, scored=False):
    stack = np.load(stack_path, mmap_mode="r", allow_pickle=False)
    valid = np.load(valid_path, allow_pickle=False).astype(bool)
    interior = binary_erosion(valid, iterations=60)
    interior[:60] = interior[-60:] = interior[:, :60] = interior[:, -60:] = False
    center, responses = maps(stack, um)
    if scored:
        responses["published_detector_reference"] = np.load(HERE / "published_ink_display.npy", allow_pickle=False)
        truth = np.load(HERE / "ink.npy", allow_pickle=False)
        judged = np.load(HERE / "valid.npy", allow_pickle=False)
    report = {"name": name, "voxel_um": um, "valid_ratio": float(valid.mean()),
              "papyrus_texture_energy": texture_energy(center, valid, um), "comparisons": {}}
    images = [center]
    for metric, response in responses.items():
        values = response[interior]
        z = (response - values.mean()) / max(values.std(), 1e-6)
        stroke, horizontal, components, long_marks = shape_horiz(z, interior, um)
        result = {"share_hot_in_strokes": stroke, "share_long_horizontal": horizontal,
                  "number_components": components, "number_long": long_marks}
        if scored:
            result.update(compare_with_trace(response, truth, judged))
        report["comparisons"][metric] = result
        images.append(response)
    if scored:
        report["base_ap"] = float(truth[judged].mean())
        images.append(np.load(HERE / "expert_trace.npy", allow_pickle=False).astype(float))
    mini = []
    for img in images:
        low, high = np.percentile(img[interior], [3, 99])
        intensity = np.clip((img - low) / max(high - low, 0.1), 0, 1)
        intensity[~valid] = 0
        src = Image.fromarray(np.uint8(intensity * 255))
        src.thumbnail((340, 230))
        mini.append(src)
    canvas = Image.new("L", (340 * 3, 230 * ((len(mini) + 2) // 3)), 0)
    for i, src in enumerate(mini):
        canvas.paste(src, ((i % 3) * 340, (i // 3) * 230))
    canvas.save(HERE / f"{name}_raw_montage.png")
    return report


def main():
    target = HERE.parents[1] / "scroll_target/release_windows/z14144_w045_r27c179"
    report = [
        inspect(HERE / "ct.npy", HERE / "ct_valid.npy", 8.64, "PHerc0306B", scored=True),
        inspect(target / "corrected.npy", target / "valid.npy", 9.362, "PHerc0125_aligned"),
    ]
    (HERE / "raw_screen_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
