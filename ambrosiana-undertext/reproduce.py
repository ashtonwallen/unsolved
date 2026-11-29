"""Retrieve the official images and reproduce the two analysis crops."""

import csv
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


FOLDER = Path(__file__).resolve().parent
NATIVE_VIEW = "036v-rle-native-view.jpg"
REGIONS = {
    "left": (560, 435, 2170, 2090),
    "right": (2080, 435, 3140, 2090),
}


def main():
    with (FOLDER / "image_sources.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            path = FOLDER / row["file"]
            if path.exists():
                continue
            with urlopen(row["url"], timeout=30) as response:
                data = response.read()
            if not data.startswith(bytes.fromhex("ffd8ff")):
                raise ValueError(f"Expected a JPEG for {path.name}")
            path.write_bytes(data)

    with Image.open(FOLDER / NATIVE_VIEW) as image:
        for side, box in REGIONS.items():
            rgb = np.asarray(image.crop(box).convert("RGB"), dtype=np.float32)
            # Dark horizontal strokes remain visible in both channels.
            # Their maximum reduces much of the bright yellow overtext.
            intensity = np.maximum(rgb[:, :, 0], rgb[:, :, 1])
            flattened = intensity - gaussian_filter(intensity, sigma=16)
            low, high = np.percentile(flattened, (4, 96))
            gray = np.clip((flattened - low) * 255 / (high - low), 0, 255)
            Image.fromarray(gray.astype(np.uint8)).save(FOLDER / f"036v-analysis-{side}.png")


if __name__ == "__main__":
    main()
