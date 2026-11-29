"""Rebuild the w00 control with native-depth indices 0,4,...,64."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np

from diagnose_841 import BUCKET


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "official_w00_holdout"
OUTPUT = HERE / "w00_isotropic"
INITIAL_ROW, INITIAL_COL = 86, 82
N_TILES = 16
ORIGINAL_DEPTH_INDICES = list(range(0, 65, 4))


def load_chunk(index):
    iy, ix = index
    chunk_url = f"{BUCKET}/0/0.{INITIAL_ROW + iy}.{INITIAL_COL + ix}"
    for attempt in range(4):
        try:
            with urlopen(chunk_url, timeout=35) as response:
                native = np.frombuffer(response.read(), dtype=np.uint8).reshape(65, 128, 128)
                array = native.reshape(65, 32, 4, 32, 4).mean((2, 4))
                return (iy, ix), array
        except (URLError, OSError, ValueError):
            if attempt == 3:
                raise


def main():
    old = np.load(PREVIOUS / "ct.npy")
    assert old.shape == (17, 512, 512)
    new = np.empty_like(old)
    errors = []
    indexes = [(iy, ix) for iy in range(N_TILES) for ix in range(N_TILES)]
    with ThreadPoolExecutor(max_workers=14) as executor:
        for count, ((iy, ix), original) in enumerate(executor.map(load_chunk, indexes), 1):
            window = np.s_[:, 32 * iy:32 * (iy + 1), 32 * ix:32 * (ix + 1)]
            selected = original[ORIGINAL_DEPTH_INDICES]
            new[window] = np.rint(selected).astype(np.uint8)
            errors.append(float(np.abs(original[:17] - old[window]).mean()))
            if count % 32 == 0:
                print(f"{count}/{len(indexes)} source chunks", flush=True)
    if not max(errors) < 1.5:
        raise ValueError(f"Failed same-XY registration check with native source; MAE={max(errors):.3f}")
    OUTPUT.mkdir(exist_ok=True)
    np.save(OUTPUT / "ct.npy", new)
    for mask in ("ink.npy", "valid.npy"):
        np.save(OUTPUT / mask, np.load(PREVIOUS / mask))
    metadata = json.loads((PREVIOUS / "metadata.json").read_text(encoding="utf-8"))
    metadata.update({
        "ct_source": "Official w00 Zarr level 0 derived from the 2.403 µm scan, 4×4 XY means and raw planes 0,4,...,64",
        "nominal_spacing_um_zyx": [9.612, 9.612, 9.612],
        "orig_depth_indices": ORIGINAL_DEPTH_INDICES,
        "orig_depth_center": 32,
        "old_level_2_original_depth_indices": list(range(17)),
        "old_level_2_same_xy_depth_0_16_mean_absolute_gray_level_difference": float(np.mean(errors)),
        "old_level_2_same_xy_depth_0_16_max_chunk_mean_absolute_gray_level_difference": max(errors),
        "calibration_limit": "Native 9.366 µm CT was a separate scan at different energy and propagation distance.",
        "ct_nonzero_pixels": int(np.count_nonzero(new)),
    })
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
