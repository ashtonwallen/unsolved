"""Extract a small native-CT control from the public PHerc. 0306B claim."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from numcodecs import get_codec


HERE = Path(__file__).resolve().parent
REVISION = "f435998b55269762942a979052044309b29650ac"
SOURCE = (f"https://huggingface.co/datasets/Prodigle/pherc0306b-first-letters/resolve/{REVISION}"
          "/results/claim_surface_render_41layers.zarr/0")
SUBMISSION = ("https://github.com/SirProdigle/pherc0306b-first-letters/tree/"
              "feabff6c54f95bd8e52a90e0a7a76881ee67d4cc/submission")
ROWS = slice(2048, 3072)
COLS = slice(2688, 3712)


def retrieve(key):
    for attempt in range(3):
        try:
            with urlopen(f"{SOURCE}/{key}", timeout=20) as request:
                return request.read()
        except TimeoutError:
            if attempt == 2:
                raise


def main():
    meta = json.loads(retrieve(".zarray"))
    shape = tuple(meta["chunks"])
    if shape != (41, 128, 128) or meta["dtype"] != "|u1":
        raise ValueError("Unexpected chunk shape or CT encoding")
    depth, tile, _ = shape
    y_ids = range(ROWS.start // tile, ROWS.stop // tile)
    x_ids = range(COLS.start // tile, COLS.stop // tile)
    chunks = [(y, x) for y in y_ids for x in x_ids]
    output = np.empty((depth, ROWS.stop - ROWS.start, COLS.stop - COLS.start), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for (y, x), data in zip(chunks, pool.map(lambda item: retrieve(f"0/{item[0]}/{item[1]}"), chunks), strict=True):
            raw = np.frombuffer(get_codec(meta["compressor"]).decode(data), dtype=np.uint8)
            iy, ix = y * tile - ROWS.start, x * tile - COLS.start
            output[:, iy:iy + tile, ix:ix + tile] = raw.reshape(shape)
    valid = np.count_nonzero(output, axis=0) >= depth // 2
    if valid.mean() < 0.85:
        raise ValueError("Most of the proposed control crop is off the sheet")
    file = HERE / "ct.npy"
    np.save(file, output)
    np.save(HERE / "ct_valid.npy", valid)
    facts = {
        "scroll": "PHerc. 0306B", "volume": "20250521133212", "voxel_um": 8.64,
        "source": SOURCE, "submission": SUBMISSION, "depth_center": 20, "shape_zyx": output.shape,
        "source_crop_yxyx": [ROWS.start, COLS.start, ROWS.stop, COLS.stop],
        "axes": "stored ZYX; published reading images flip Y only",
        "valid_fraction": float(valid.mean()), "ct_sha256": hashlib.file_digest(file.open("rb"), "sha256").hexdigest(),
        "control_note": "The source is independently papyrologist-confirmed text from an awarded First Letters submission. "
                        "Reader V3 reports no eligible scrolls in training, and the PHerc. 306B winning model A-hn "
                        "used machine labels elsewhere on this scroll, excluding the claim box.",
    }
    (HERE / "provenance.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
