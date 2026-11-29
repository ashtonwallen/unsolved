"""Render RGB-derived views of the NLI undertext for inspection."""
from pathlib import Path
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
PREVIEW_WIDTH = 1800

REGIONS = {
    "recto-upper": ("recto", (325, 420, 1540, 1040)),
    "recto-middle": ("recto", (270, 1010, 1575, 1750)),
    "recto-lower": ("recto", (270, 1730, 1510, 2255)),
    "verso-upper": ("verso", (183, 520, 1415, 1060)),
    "verso-middle": ("verso", (170, 1045, 1470, 1510)),
    "verso-lower": ("verso", (205, 1490, 1450, 1925)),
    "verso-bottom": ("verso", (285, 1900, 1450, 2320)),
}

def enhance(rgb, view):
    log_r, log_g, log_b = np.moveaxis(np.log(rgb.astype(np.float32) + 2), -1, 0)
    if view == "green":
        channel = log_g
    elif view == "red":
        channel = log_r
    elif view == "blue":
        channel = log_b
    elif view == "chroma":
        channel = log_b - log_r
    elif view == "neutral":
        channel = log_r - 0.55 * (log_b - log_r)
    else:
        raise ValueError(view)

    residual = channel - cv2.GaussianBlur(channel, (0, 0), 11)
    lo, hi = np.quantile(residual, (0.04, 0.93))
    return (np.clip((residual - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

def inspect(name, view, full, xy=None, width=None):
    side, box = REGIONS[name]
    if xy is not None:
        box = xy
    source = Image.open(ROOT / f"{side}-{'full' if full else 'preview'}.jpg")
    scale = source.width / PREVIEW_WIDTH
    crop = source.crop(tuple(round(point * scale) for point in box))
    if width is None:
        width = box[2] - box[0]
    crop = crop.resize((width, round(crop.height * width / crop.width)), Image.Resampling.LANCZOS)
    if view == "rgb":
        plate = crop
    else:
        plate = Image.fromarray(enhance(np.asarray(crop), view)).convert("RGB")
    result = Image.new("RGB", (plate.width + 48, plate.height + 27), "white")
    result.paste(plate, (48, 27))
    captions = ImageDraw.Draw(result)
    captions.text((5, 5), f"{name}: {view}, preview-pixel bounds {box}", fill="black")
    for y in range((box[1]+49)//50*50, box[3], 50):
        gy = 27 + round((y - box[1]) * plate.height / (box[3] - box[1]))
        captions.line((37, gy, 47, gy), fill="black")
        captions.text((4, gy-5), str(y), fill="black")
    for x in range((box[0]+99)//100*100, box[2], 100):
        gx = 48 + round((x - box[0]) * plate.width / (box[2] - box[0]))
        captions.line((gx, 20, gx, 26), fill="black")
        captions.text((gx-11, 9), str(x), fill="black")
    coordinates = "" if xy is None else "_" + "_".join(str(v) for v in xy)
    result.save(ROOT / f"{name}-{view}{coordinates}.png")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    parser.add_argument("--views", nargs="+", default=["rgb", "green", "neutral", "chroma"])
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--xy", nargs=4, type=int)
    parser.add_argument("--width", type=int)
    args = parser.parse_args()
    for name in args.regions:
        for view in args.views:
            inspect(name, view, args.full, args.xy, args.width)

if __name__ == "__main__":
    main()
