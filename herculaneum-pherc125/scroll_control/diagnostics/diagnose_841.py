"""Audit source pyramid binning and lateral alignment of available controls."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate
from sklearn.metrics import average_precision_score, roc_auc_score
import tifffile


HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent
PILOT = CONTROL.parent / "scroll_pilot"
BUCKET = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/841/w00/w00.zarr"


def get_native_chunk(iy, ix):
    url = f"{BUCKET}/0/0.{86+iy}.{82+ix}"
    with urlopen(url, timeout=30) as file:
        array = np.frombuffer(file.read(), dtype=np.uint8)
    return iy, ix, array.reshape(65, 128, 128)


def compare_pyramid(ct):
    positions = [(0, 0), (3, 0), (0, 3), (8, 8), (15, 15)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        result = list(executor.map(lambda p: get_native_chunk(*p), positions))
    checks = []
    for iy, ix, native in result:
        target = ct[:, 32 * iy:32 * (iy + 1), 32 * ix:32 * (ix + 1)]
        lateral = native.reshape(65, 32, 4, 32, 4).mean((2, 4))
        center_average = np.pad(lateral, ((2, 1), (0, 0), (0, 0)), mode="edge")
        center_average = center_average.reshape(17, 4, 32, 32).mean(1)
        padded = np.pad(lateral, ((0, 3), (0, 0), (0, 0)), mode="edge")
        aligned_average = padded.reshape(17, 4, 32, 32).mean(1)
        result = {
            "chunk_yx": [iy, ix],
            "mae_means_grouped_from_first_plane": float(np.abs(aligned_average - target).mean()),
            "mae_axial_means_centered_on_stride_four": float(np.abs(center_average - target).mean()),
            "mae_every_fourth_plane": float(np.abs(lateral[::4] - target).mean()),
            "best_match_original_plane_per_binned_plane": np.argmin(
                np.abs(lateral[:, None] - target[None, :]).mean((-2, -1)), axis=0
            ).tolist(),
        }
        checks.append(result)
    return checks


def scores(truth, values):
    return {
        "ap": float(average_precision_score(truth, values)),
        "auc": float(roc_auc_score(truth, values)),
    }


def map_alignment(label, valid, result):
    # Keep the same positive and negative pixels at all searched shifts.
    side = 64
    core = valid.copy()
    core[:side] = core[-side:] = core[:, :side] = core[:, -side:] = False
    truth = label[core]
    weighted = np.zeros(label.shape, dtype=np.float32)
    weighted[core] = truth - truth.mean()
    row, col = np.where(core)
    transforms = {f"rot{n * 90}": np.rot90(result, n) for n in range(4)}
    transforms.update({f"flip-{name}": np.fliplr(img) for name, img in list(transforms.items())})
    possibilities = {}
    for name, img in transforms.items():
        # A narrow response ridge caused by rolling won't dominate the selected alignment.
        correlation = correlate(img.astype("float32"), weighted, mode="same", method="fft")
        middle = np.array(img.shape) // 2
        small = correlation[middle[0]-side:middle[0]+side+1, middle[1]-side:middle[1]+side+1]
        offsets = [(0, 0), tuple(int(p - side) for p in np.unravel_index(small.argmax(), small.shape))]
        for shift in dict.fromkeys(offsets):
            values = img[row + shift[0], col + shift[1]]
            possibilities[(name, shift)] = scores(truth, values)
    most = sorted(possibilities, key=lambda key: possibilities[key]["ap"], reverse=True)
    return {
        "baseline_core": possibilities[("rot0", (0, 0))],
        "best_uncorrected_orientation": max(
            ({"orientation": name, **report} for (name, shift), report in possibilities.items() if shift == (0, 0)),
            key=lambda item: item["ap"],
        ),
        "best_post_hoc_alignments": [
            {"orientation": name, "sample_at_dydx": list(shift), **possibilities[(name, shift)]}
            for name, shift in most[:4]
        ],
        "core_ink_fraction": float(truth.mean()),
    }


def inspect(name, control_dir, prediction_dir, flavor):
    ct = np.load(control_dir / "ct.npy")
    label = np.load(control_dir / "ink.npy").astype(bool)
    valid = np.load(control_dir / "valid.npy").astype(bool)
    entries = {
        "name": name,
        "ink_fraction": float(label[valid].mean()),
        "ct_mean_by_depth": np.round(ct[:, valid].mean(axis=1), 2).tolist(),
        "raw_ct_pixel_auc_by_depth": [round(roc_auc_score(label[valid], a[valid]), 4) for a in ct],
    }
    if name == "w00":
        try:
            entries["source_pyramid"] = compare_pyramid(ct)
        except Exception as issue:
            entries["pyramid_failure"] = str(issue)
    for orientation in ("forward", "reverse"):
        suffix = "_reverse" if orientation == "reverse" else ""
        path = prediction_dir / f"seed42_{flavor}_+0{suffix}.tif"
        if not path.exists():
            continue
        result = tifffile.imread(path)
        entries[orientation] = {
            **scores(label[valid], result[valid]),
            **map_alignment(label, valid, result),
        }
    return entries


def main():
    entries = [inspect("w00", CONTROL / "official_w00_holdout", PILOT / "known_official", "native")]
    entries.extend(inspect(f"tile{i:02d}", CONTROL / f"native_tile_{i:02d}", PILOT / f"control_{i:02d}", "original")
                   for i in (0, 1, 3, 4))
    (HERE / "diagnostic_841.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    for item in entries:
        print(item["name"], "ink fraction", round(item["ink_fraction"], 3))
        for side in ("forward", "reverse"):
            if side in item:
                print(side, round(item[side]["ap"], 3), item[side]["best_post_hoc_alignments"][0])
    if "source_pyramid" in entries[0]:
        print(entries[0]["source_pyramid"])


if __name__ == "__main__":
    main()
