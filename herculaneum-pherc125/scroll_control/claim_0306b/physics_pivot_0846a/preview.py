"""Read a few axial PHerc. 846A preview planes using S3 byte ranges."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import requests


HERE = Path(__file__).resolve().parent
ROOT = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846A"
HI = f"{ROOT}/volumes/20260319102732-2.403um-0.2m-77keV-masked.zarr"
M7 = f"{ROOT}/representations/predictions/surfaces/20260319102732-surface-20260413222639-surface-m7-L2-th0.2.zarr/0"


def read_plane(z, level, box=None):
    url = f"{HI}/{level}"
    metadata = requests.get(f"{url}/.zarray", timeout=20).json()
    dc, yc, xc = metadata["chunks"]
    assert metadata["compressor"] is None and metadata["dtype"] == "|u1"
    if box is None:
        box = (0, metadata["shape"][1], 0, metadata["shape"][2])
    y0, y1, x0, x1 = box
    q, r = divmod(z, dc)
    offset = r * yc * xc
    y_idx = range(y0 // yc, (y1 + yc - 1) // yc)
    x_idx = range(x0 // xc, (x1 + xc - 1) // xc)
    chunks = list(product(y_idx, x_idx))
    out = np.zeros((len(y_idx) * yc, len(x_idx) * xc), dtype=np.uint8)
    def get(item):
        iy, ix = item
        response = requests.get(f"{url}/{q}/{iy}/{ix}", timeout=20,
                                headers={"Range": f"bytes={offset}-{offset + yc * xc - 1}"})
        if response.status_code == 404:
            return np.zeros((yc, xc), dtype=np.uint8)
        response.raise_for_status()
        if response.status_code != 206:
            raise ValueError("Unexpected S3 chunk range status")
        return np.frombuffer(response.content, dtype=np.uint8).reshape(yc, xc)
    with ThreadPoolExecutor(max_workers=16) as pool:
        for (iy, ix), plane in zip(chunks, pool.map(get, chunks), strict=True):
            yy, xx = (iy - min(y_idx)) * yc, (ix - min(x_idx)) * xc
            out[yy:yy + yc, xx:xx + xc] = plane
    return out[y0 % yc:y0 % yc + y1 - y0, x0 % xc:x0 % xc + x1 - x0]


def plot_plane(image, level, z, output, box=None):
    if box is None:
        box = (0, image.shape[0], 0, image.shape[1])
    y0, y1, x0, x1 = box
    lo, hi = np.percentile(image[image > 0], [1, 99])
    tone = np.uint8(np.clip((image.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255)
    canvas = Image.new("RGB", (image.shape[1] + 55, image.shape[0] + 42), "white")
    canvas.paste(Image.fromarray(tone), (53, 24))
    pen = ImageDraw.Draw(canvas)
    pen.text((5, 5), f"Native high-resolution CT preview · pyramid level {level}, z={z}", fill="black")
    tick = 100 if level >= 4 else 250
    for x in range((x0 + tick - 1) // tick * tick, x1, tick):
        pen.text((50 + x - x0, image.shape[0] + 25), str(x), fill="black")
    for y in range((y0 + tick - 1) // tick * tick, y1, tick):
        pen.text((5, 24 + y - y0), str(y), fill="black")
    canvas.save(output)


if __name__ == "__main__":
    for z in (190, 300):
        image = read_plane(z, level=5)
        np.save(HERE / f"l5_z{z}.npy", image)
        plot_plane(image, 5, z, HERE / f"l5_z{z}.png")
