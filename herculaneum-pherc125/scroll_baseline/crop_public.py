"""Export a bounded crop from the public w035 native Zarr 2 surface."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import math
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np


W035 = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/segments/"
    "20260317000000-w035_2026031718/surface-volumes/"
    "9.362um-1.2m-113keV-volume-20250728140407.zarr/0"
)


def get(url):
    for pause in (0, 1, 2, 4):
        time.sleep(pause)
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code < 500 or pause == 4:
                raise
        except (TimeoutError, urllib.error.URLError):
            if pause == 4:
                raise


def uncompressed_crop(url, yx_roi):
    meta = json.loads(get(f"{url}/.zarray"))
    if meta["zarr_format"] != 2 or meta["filters"]:
        raise ValueError("This crop reader expects unfiltered Zarr v2")
    codec = None
    if meta["compressor"] is not None:
        import numcodecs
        codec = numcodecs.get_codec(meta["compressor"])
    starts = (0, yx_roi[0], yx_roi[2])
    stops = (meta["shape"][0], yx_roi[1], yx_roi[3])
    for start, stop, size in zip(starts, stops, meta["shape"]):
        if not 0 <= start < stop <= size:
            raise ValueError(f"Invalid ROI {yx_roi} for {meta['shape']}")
    chunk_shape = tuple(meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    selection = np.full(
        tuple(stop - start for start, stop in zip(starts, stops)),
        meta["fill_value"],
        dtype=dtype,
    )
    chunks = list(itertools.product(*[
        range(start // block, math.ceil(stop / block))
        for start, stop, block in zip(starts, stops, chunk_shape)
    ]))
    separator = meta.get("dimension_separator", ".")

    def fetch(index):
        return index, get(f"{url}/{separator.join(map(str, index))}")

    with ThreadPoolExecutor(max_workers=10) as pool:
        for index, raw in pool.map(fetch, chunks):
            if raw is None:
                continue
            if codec is not None:
                raw = codec.decode(raw)
            sample = np.frombuffer(raw, dtype=dtype).reshape(chunk_shape, order=meta["order"])
            origin = tuple(i * block for i, block in zip(index, chunk_shape))
            left = tuple(max(start, offset) for start, offset in zip(starts, origin))
            right = tuple(min(stop, offset + block) for stop, offset, block in zip(stops, origin, chunk_shape))
            target = tuple(slice(lo - start, hi - start) for lo, hi, start in zip(left, right, starts))
            source = tuple(slice(lo - offset, hi - offset) for lo, hi, offset in zip(left, right, origin))
            selection[target] = sample[source]
    return selection, len(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--roi", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1"))
    parser.add_argument("--url", default=W035)
    args = parser.parse_args()
    pixels, chunks = uncompressed_crop(args.url.rstrip("/"), args.roi)
    np.save(args.output, pixels)
    print(json.dumps({"path": str(args.output), "shape_zyx": pixels.shape, "dtype": str(pixels.dtype),
                      "nonzero": int(np.count_nonzero(pixels)), "roi_yxyx": args.roi, "chunks": chunks}))


if __name__ == "__main__":
    main()
