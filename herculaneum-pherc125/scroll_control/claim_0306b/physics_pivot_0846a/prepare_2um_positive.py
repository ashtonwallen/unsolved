"""Extract a native 2.403 µm control using the official 841/w00 masks."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from urllib.request import urlopen

import numpy as np
import tifffile

from preview import HERE


ROOT = HERE.parents[1]
SOURCE = "https://huggingface.co/buckets/scrollprize/datasets/resolve/ink/841/w00"
WINDOW_YX = (11008, 10496)
WINDOW_SIDE = 2048
SIDE = 768
CHUNK = 128
LAYERS = 65


def read_mask(kind, region):
    file = ROOT / "841_w00" / f"w00_{kind}_v2.tif"
    return tifffile.imread(file)[region] != 0


def fetch(coordinates):
    iy, ix = coordinates
    url = f"{SOURCE}/w00.zarr/0/0.{iy}.{ix}"
    with urlopen(url, timeout=40) as response:
        content = response.read()
    expected = LAYERS * CHUNK * CHUNK
    if len(content) != expected:
        raise ValueError(f"Unexpected CT chunk size at {iy},{ix}: {len(content)}")
    return coordinates, np.frombuffer(content, dtype=np.uint8).reshape(LAYERS, CHUNK, CHUNK)


def main():
    y0, x0 = WINDOW_YX
    region = np.s_[y0:y0 + WINDOW_SIDE, x0:x0 + WINDOW_SIDE]
    labels = read_mask("inklabels", region)
    judged = read_mask("supervision_mask", region) & read_mask("validation_mask", region)
    candidates = []
    for y in range(0, WINDOW_SIDE - SIDE + 1, CHUNK):
        for x in range(0, WINDOW_SIDE - SIDE + 1, CHUNK):
            crop = np.s_[y:y + SIDE, x:x + SIDE]
            ink = labels[crop] & judged[crop]
            blank = ~labels[crop] & judged[crop]
            # Keep texture-context on each side of the labeled strokes.
            inner = np.s_[65:-65, 65:-65]
            score = min(ink[inner].sum(), blank[inner].sum())
            candidates.append((int(score), y, x))
    _, y, x = max(candidates)
    yy, xx = y + y0, x + x0
    crop = np.s_[y:y + SIDE, x:x + SIDE]
    ink = labels[crop] & judged[crop]
    valid = judged[crop]
    start_y, start_x = yy // CHUNK, xx // CHUNK
    offsets = [(iy, ix) for iy in range(start_y, start_y + SIDE // CHUNK)
               for ix in range(start_x, start_x + SIDE // CHUNK)]
    stack = np.zeros((LAYERS, SIDE, SIDE), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for (iy, ix), values in pool.map(fetch, offsets):
            a, b = (iy - start_y) * CHUNK, (ix - start_x) * CHUNK
            stack[:, a:a + CHUNK, b:b + CHUNK] = values
    valid &= np.any(stack != 0, axis=0)
    ink &= valid
    dest = HERE / "PHerc0841_w00_native_positive"
    dest.mkdir(exist_ok=True)
    np.save(dest / "ct.npy", stack)
    np.save(dest / "ink.npy", ink)
    np.save(dest / "valid.npy", valid)
    facts = {
        "source": SOURCE, "purpose": "Positive control for the high-resolution inference path",
        "scroll": "PHerc. 0841", "segment": "w00", "shape_zyx": stack.shape,
        "voxel_um": 2.403, "crop_origin_yx": [yy, xx], "stored_center_depth": 32,
        "positive_pixels": int(ink.sum()), "reviewed_pixels": int(valid.sum()),
        "label_rule": "Intersect official v2 supervision, validation, and valid CT. Retain the official v2 labels.",
        "training_overlap": "Hecate uses the Scroll Prize ink dataset. This is a positive control only. "
                            "Model-level exclusion of this specific region is unverified.",
    }
    with (dest / "ct.npy").open("rb") as handle:
        facts["ct_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
    (dest / "provenance.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts))


if __name__ == "__main__":
    main()
