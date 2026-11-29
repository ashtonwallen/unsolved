"""Rank small features in a projected HiRISE RED image for visual review."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter


SCALES = (5, 11, 21, 33)
TILE_SIZE = 768
HALO = 100
MODES = ("bright", "dark", "dipole")


def numbers_from_label(path):
    values = {}
    for key, value in re.findall(r"(?m)^\s*([A-Z_]+)\s*=\s*(-?\d+(?:\.\d+)?)", path.read_text()):
        values[key] = float(value)
    return values


def coordinates(values, width, height, x, y):
    west, east = values["WESTERNMOST_LONGITUDE"], values["EASTERNMOST_LONGITUDE"]
    north, south = values["MAXIMUM_LATITUDE"], values["MINIMUM_LATITUDE"]
    return north - (y + 0.5) * (north - south) / height, west + (x + 0.5) * (east - west) / width


def pixels(values, width, height, lat, lon):
    west, east = values["WESTERNMOST_LONGITUDE"], values["EASTERNMOST_LONGITUDE"]
    north, south = values["MAXIMUM_LATITUDE"], values["MINIMUM_LATITUDE"]
    return round((lon - west) * width / (east - west) - 0.5), round((north - lat) * height / (north - south) - 0.5)


def detect(data):
    image = data.astype(np.float32)
    valid = minimum_filter(data > 0, size=101, mode="constant", cval=False)
    high_pass = image - uniform_filter(image, size=5)
    noise = np.sqrt(uniform_filter(high_pass**2, size=61))
    np.maximum(noise, 3, out=noise)
    scores = {mode: np.zeros_like(noise) for mode in MODES}
    sizes = {mode: np.zeros(data.shape, dtype=np.uint8) for mode in MODES}

    for size in SCALES:
        inner = uniform_filter(image, size=size)
        background = uniform_filter(image, size=2 * size + 5)
        band = (inner - background) / noise
        shift = max(2, size // 3)
        dx = np.roll(band, shift, axis=1) - np.roll(band, -shift, axis=1)
        dy = np.roll(band, shift, axis=0) - np.roll(band, -shift, axis=0)
        for mode, score in zip(MODES, (band, -band, np.hypot(dx, dy)), strict=True):
            better = valid & (score > scores[mode])
            sizes[mode][better] = size
            scores[mode][better] = score[better]
    return scores, sizes, valid


def shortlist(scores, sizes, x0, y0, core, maximum):
    candidates = []
    for mode in MODES:
        score = scores[mode]
        peaks = (score == maximum_filter(score, size=25)) & (score > 0)
        yy, xx = np.nonzero(peaks[core])
        yy += core[0].start
        xx += core[1].start
        ranking = np.argsort(score[yy, xx])[::-1][:maximum]
        candidates.extend(
            (mode, float(score[y, x]), x0 + int(x), y0 + int(y), int(sizes[mode][y, x]))
            for y, x in zip(yy[ranking], xx[ranking], strict=True)
        )
    return candidates


def chip(image, x, y, size):
    half = size // 2
    tile = image[max(0, y - half):y + half, max(0, x - half):x + half]
    rgb = np.zeros((size, size), dtype=np.uint8)
    valid = tile[tile > 0]
    if valid.size:
        low, high = np.percentile(valid, [1, 99])
        rgb[:tile.shape[0], :tile.shape[1]] = np.clip(
            (tile.astype(np.float32) - low) * 255 / max(high - low, 1), 0, 255
        )
    return Image.fromarray(rgb).convert("RGB")


def sheet(image, candidates, destination):
    columns = 6
    panel_width, panel_height = 222, 132
    overview = Image.new(
        "RGB", (columns * panel_width, ((len(candidates) + columns - 1) // columns) * panel_height),
        "#101820",
    )
    draw = ImageDraw.Draw(overview)
    for index, (mode, score, x, y, scale) in enumerate(candidates):
        col = (index % columns) * panel_width
        row = (index // columns) * panel_height
        close = chip(image, x, y, 54).resize((108, 108), Image.Resampling.NEAREST)
        wide = chip(image, x, y, 160).resize((108, 108), Image.Resampling.BILINEAR)
        overview.paste(close, (col, row))
        overview.paste(wide, (col + 110, row))
        draw.text((col + 3, row + 110), f"{mode} {index + 1} / {score:.2f} / {scale} px", fill="white")
        for center in (col + 54, col + 164):
            draw.line((center - 7, row + 54, center - 3, row + 54), fill="#edbf38")
            draw.line((center + 3, row + 54, center + 7, row + 54), fill="#edbf38")
    overview.save(destination)


def check_controls(image, projection, output, controls):
    height, width = image.shape
    for spec in controls:
        label, lat, lon = spec.split(",")
        x, y = pixels(projection, width, height, float(lat), float(lon))
        if not (180 < x < width - 180 and 180 < y < height - 180):
            print(label, "outside image", x, y)
            continue
        cx, cy = x - 180, y - 180
        data = image[cy:y + 180, cx:x + 180]
        scores, scales, _ = detect(data)
        # The 2016 map positions have tens of metres of offset in the 2019 frame.
        core = (slice(52, 308), slice(52, 308))
        records = shortlist(scores, scales, cx, cy, core, 12)
        with (output / f"{label}.csv").open("w", newline="") as stream:
            table = csv.writer(stream)
            table.writerow(("mode", "score", "x", "y", "scale_px", "distance_m"))
            for mode, score, xx, yy, scale in records:
                table.writerow((mode, score, xx, yy, scale, np.hypot(x - xx, y - yy) * projection["MAP_SCALE"]))
        image_chip = chip(image, x, y, 320)
        draw = ImageDraw.Draw(image_chip)
        draw.ellipse((155, 155, 165, 165), outline="#edbf38")
        image_chip.save(output / f"{label}-location.png")
        sheet(image, records, output / f"{label}-ranked.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", type=Path)
    parser.add_argument("--control", action="append", default=[], help="NAME,LAT,LON_E")
    parser.add_argument("--review-count", type=int, default=48)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # The projected PDS product is larger than Pillow's default pixel limit.
    projection = numbers_from_label(args.label or args.image.with_suffix(".LBL"))
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(args.image) as original:
        image = np.asarray(original)
    height, width = image.shape
    print(f"Decoded {width} x {height} pixels ({image.dtype})", flush=True)
    if args.control:
        check_controls(image, projection, args.output, args.control)
        return

    candidates = []
    eligible_count = 0
    for y in range(0, height, TILE_SIZE):
        for x in range(0, width, TILE_SIZE):
            x0, y0 = max(0, x - HALO), max(0, y - HALO)
            data = image[y0:y + TILE_SIZE + HALO, x0:x + TILE_SIZE + HALO]
            if np.count_nonzero(data) == 0:
                continue
            core = (
                slice(y - y0, min(y + TILE_SIZE, height) - y0),
                slice(x - x0, min(x + TILE_SIZE, width) - x0),
            )
            scores, sizes, valid = detect(data)
            eligible_count += np.count_nonzero(valid[core])
            candidates.extend(shortlist(scores, sizes, x0, y0, core, 4))
        if (y // TILE_SIZE) % 8 == 0:
            print(f"Scanned rows through {min(y + TILE_SIZE, height)}", flush=True)

    print(f"Eligible pixels {eligible_count}, {eligible_count * projection['MAP_SCALE']**2 / 1e6:.4f} km²")
    for mode in MODES:
        ranked = sorted((candidate for candidate in candidates if candidate[0] == mode),
                        key=lambda entry: -entry[1])
        with (args.output / f"{mode}-ranked.csv").open("w", newline="") as stream:
            table = csv.writer(stream)
            table.writerow(("rank", "score", "x", "y", "scale_px", "lat_n", "lon_e"))
            for rank, (_, score, x, y, scale) in enumerate(ranked, start=1):
                lat, lon = coordinates(projection, width, height, x, y)
                table.writerow((rank, f"{score:.4f}", x, y, scale, f"{lat:.7f}", f"{lon:.7f}"))
        sheet(image, ranked[:args.review_count], args.output / f"{mode}-review.jpg")
        print(mode, len(ranked), "tile-retained candidates", flush=True)


if __name__ == "__main__":
    main()
