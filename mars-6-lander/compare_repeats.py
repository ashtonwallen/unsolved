"""Register and compare ranked HiRISE features in two projected RED products."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from screen_strip import MODES, chip, numbers_from_label, pixels


TEMPLATE_HALF = 68
SEARCH_RADIUS = 240
NO_FEATURE_RADIUS = 28


def contextual_texture(image):
    image = image.astype(np.float32)
    return cv2.GaussianBlur(image, (0, 0), 2) - cv2.GaussianBlur(image, (0, 0), 12)


def register(first, second, x, y, prediction_x, prediction_y):
    half = TEMPLATE_HALF
    radius = SEARCH_RADIUS
    first_chip = first[y - half:y + half, x - half:x + half]
    if first_chip.shape != (2 * half, 2 * half) or np.any(first_chip == 0):
        return None
    second_height, second_width = second.shape
    left = max(0, prediction_x - radius - half)
    right = min(second_width, prediction_x + radius + half)
    top = max(0, prediction_y - radius - half)
    bottom = min(second_height, prediction_y + radius + half)
    search = second[top:bottom, left:right]
    if search.shape[0] < 2 * half or search.shape[1] < 2 * half:
        return None

    texture_first = contextual_texture(first_chip)
    texture_second = contextual_texture(search)
    mask = np.ones(texture_first.shape, dtype=np.uint8)
    mask[half - NO_FEATURE_RADIUS:half + NO_FEATURE_RADIUS,
         half - NO_FEATURE_RADIUS:half + NO_FEATURE_RADIUS] = 0
    correlation = cv2.matchTemplate(texture_second, texture_first, cv2.TM_CCOEFF_NORMED, mask=mask)
    enough_data = cv2.matchTemplate((search > 0).astype(np.float32),
                                    np.ones(first_chip.shape, np.float32), cv2.TM_CCORR)
    correlation[(enough_data < first_chip.size - 0.5) | ~np.isfinite(correlation)] = -1
    _, best, _, (dx, dy) = cv2.minMaxLoc(correlation)
    if best < 0:
        return None
    result_x, result_y = left + dx + half, top + dy + half
    if max(abs(result_x - prediction_x), abs(result_y - prediction_y)) >= radius - 8:
        return None
    correlation[max(0, dy - 12):dy + 13, max(0, dx - 12):dx + 13] = -1
    runner_up = float(np.max(correlation))
    return result_x, result_y, best, runner_up


def candidate_rows(directory):
    for mode in MODES:
        with (directory / f"{mode}-ranked.csv").open(newline="") as stream:
            for record in csv.DictReader(stream):
                yield mode, record


def comparison_sheet(first, second, records, path):
    cols, panel_width, panel_height = 4, 268, 149
    rows = (len(records) + cols - 1) // cols
    overview = Image.new("RGB", (cols * panel_width, rows * panel_height), "#111820")
    draw = ImageDraw.Draw(overview)
    for index, record in enumerate(records):
        x, y = record["x_first"], record["y_first"]
        xx, yy = record["x_repeat"], record["y_repeat"]
        px, py = (index % cols) * panel_width, (index // cols) * panel_height
        for offset, data, column, row in ((0, first, x, y), (132, second, xx, yy)):
            crop = chip(data, column, row, 66).resize((132, 132), Image.Resampling.NEAREST)
            overview.paste(crop, (px + offset, py))
            center = px + offset + 66
            draw.line((center - 9, py + 66, center - 4, py + 66), fill="#edbf38")
            draw.line((center + 4, py + 66, center + 9, py + 66), fill="#edbf38")
        draw.text((px + 4, py + 132),
                  f"{record['mode']} {record['screen_rank']} / r={record['correlation']:.2f}",
                  fill="white")
    overview.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("first_label", type=Path)
    parser.add_argument("repeat_label", type=Path)
    parser.add_argument("rankings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-mode", type=int, default=24)
    parser.add_argument("--offset", type=int, nargs=2, default=(0, 0),
                        metavar=("X", "Y"), help="Approximate repeat-frame offset in pixels")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    first_projection = numbers_from_label(args.first_label)
    repeat_projection = numbers_from_label(args.repeat_label)
    for key in ("MAP_SCALE", "CENTER_LATITUDE", "CENTER_LONGITUDE"):
        if first_projection[key] != repeat_projection[key]:
            raise ValueError(f"Projection {key} differs between the two images")

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(args.first) as first_source, Image.open(args.repeat) as repeat_source:
        first = np.asarray(first_source)
        second = np.asarray(repeat_source)
    print("Decoded", first.shape, second.shape, flush=True)
    height, width = second.shape
    records = []
    summaries = {mode: {"rankings_checked": 0, "inside": 0, "accepted": 0} for mode in MODES}
    for mode, entry in candidate_rows(args.rankings):
        counts = summaries[mode]
        if counts["accepted"] >= args.per_mode or counts["inside"] >= 5 * args.per_mode:
            continue
        counts["rankings_checked"] += 1
        x, y = int(entry["x"]), int(entry["y"])
        if any((x - e["x_first"])**2 + (y - e["y_first"])**2 < 16**2 for e in records):
            continue
        lat, lon = float(entry["lat_n"]), float(entry["lon_e"])
        label_x, label_y = pixels(repeat_projection, width, height, lat, lon)
        xx, yy = label_x + args.offset[0], label_y + args.offset[1]
        if not (0 <= xx < width and 0 <= yy < height) or second[yy, xx] == 0:
            continue
        counts["inside"] += 1
        found = register(first, second, x, y, xx, yy)
        if found is None:
            continue
        rx, ry, score, runner_up = found
        if score < 0.45 or score - runner_up < 0.05:
            continue
        counts["accepted"] += 1
        records.append(dict(
            mode=mode, screen_rank=int(entry["rank"]), x_first=x, y_first=y,
            x_repeat=rx, y_repeat=ry, x_label_prediction=label_x, y_label_prediction=label_y,
            lat_n=lat, lon_e=lon, correlation=score, distant_runner_up=runner_up,
        ))

    print(summaries, flush=True)
    if not records:
        raise RuntimeError("No contextual matches passed both thresholds")
    with (args.output / "accepted-matches.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for mode in MODES:
        subset = [record for record in records if record["mode"] == mode]
        if subset:
            comparison_sheet(first, second, subset, args.output / f"{mode}-repeat-review.jpg")


if __name__ == "__main__":
    main()
