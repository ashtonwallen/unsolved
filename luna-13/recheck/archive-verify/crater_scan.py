"""Rank small crater hypotheses across independently illuminated LROC images."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter
from pyproj import Geod

from orbital_tiles import FRAMES, ROOT, MOON_RADIUS, METERS_PER_LAT, METERS_PER_LON


cv2.setNumThreads(4)
GEOD = Geod(a=MOON_RADIUS, b=MOON_RADIUS)


@dataclass
class Frame:
    image: np.ndarray
    valid: np.ndarray
    feature: dict
    lon: float
    lat: float
    deg: float

    @property
    def name(self):
        return self.feature["properties"]["product_id"]


def load(path):
    with np.load(path) as d:
        image = d["image"]
        valid = np.isfinite(image)
        return Frame(image, valid, json.loads(str(d["feature"])),
                     float(d["lon"]), float(d["lat"]), float(d["deg"]))


def sun_azimuth(frame):
    pp = frame.feature["properties"]
    az, _, _ = GEOD.inv(frame.lon, frame.lat, pp["sub_solar_longitude"], pp["sub_solar_latitude"])
    return math.radians(az)


def highpass(image, valid, small, large):
    image = np.where(valid, image, np.median(image[valid])).astype(np.float32)
    filtered = cv2.GaussianBlur(image, (0, 0), small) - cv2.GaussianBlur(image, (0, 0), large)
    return filtered


def align_to(reference, moving):
    """Estimate map registration from many separate terrain tie points."""
    if (reference.lon, reference.lat, reference.deg, reference.image.shape) != (
        moving.lon, moving.lat, moving.deg, moving.image.shape
    ):
        raise ValueError("Images must start on the same map grid")
    first = highpass(reference.image, reference.valid, 2.2, 12)
    second = highpass(moving.image, moving.valid, 2.2, 12)
    height, width = first.shape
    pad, rad = 120, 90
    margin = pad + rad + 2
    origin, matched, scores = [], [], []
    is_inverted = math.cos(sun_azimuth(reference) - sun_azimuth(moving)) < 0
    for y in range(margin, height - margin, 235):
        for x in range(margin, width - margin, 235):
            target = np.s_[y-rad:y+rad+1, x-rad:x+rad+1]
            search = np.s_[y-rad-pad:y+rad+pad+1, x-rad-pad:x+rad+pad+1]
            if not reference.valid[target].all() or moving.valid[search].mean() < 0.98:
                continue
            template = first[target]
            region = second[search]
            c = cv2.matchTemplate(-region if is_inverted else region, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, hit = cv2.minMaxLoc(c)
            if score < 0.26 or any(i in (0, 2 * pad) for i in hit):
                continue
            origin.append((x, y))
            matched.append((x + hit[0] - pad, y + hit[1] - pad))
            scores.append(score)
    matrix, inlier = cv2.estimateAffine2D(
        np.asarray(matched, dtype=np.float32), np.asarray(origin, dtype=np.float32),
        method=cv2.RANSAC, ransacReprojThreshold=2.2,
    ) if len(origin) >= 6 else (None, None)
    if matrix is None or inlier.sum() < 5:
        print(moving.name, "UNREGISTERED", len(origin), flush=True)
        return None
    detected = np.asarray(matched, dtype=np.float32)[inlier.ravel().astype(bool)]
    expected = np.asarray(origin, dtype=np.float32)[inlier.ravel().astype(bool)]
    residual = np.linalg.norm(cv2.transform(detected[None, :, :], matrix)[0] - expected, axis=1)
    print(moving.name, f"{len(residual)}/{len(origin)} tie points",
          f"median residual={np.median(residual):.2f}px", matrix.tolist(), flush=True)
    arr = cv2.warpAffine(moving.image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    return Frame(arr, np.isfinite(arr), moving.feature, moving.lon, moving.lat, moving.deg)


def crater_kernel(radius, east_scale, north_scale, azimuth):
    """Directional shading of a shallow bowl with most slope inside its rim."""
    pad = math.ceil(radius / min(east_scale, north_scale) + 1)
    side = np.arange(-pad, pad+1, dtype=np.float32)
    east, north = np.meshgrid(side * east_scale, -side * north_scale)
    r = np.hypot(east, north) / radius
    dot = east * math.sin(azimuth) + north * math.cos(azimuth)
    taper = np.clip(1.25 - r, 0, 1)
    # A concavity is dark on the near side and bright on the far side.
    kernel = -dot * np.exp(-0.5 * ((r - 0.61) / 0.25)**2) * taper
    return kernel.astype(np.float32)


def response(frame, diameter):
    radius = diameter / 2
    east = frame.deg * METERS_PER_LON
    north = frame.deg * METERS_PER_LAT
    kernel = crater_kernel(radius, east, north, sun_azimuth(frame))
    normal = cv2.GaussianBlur(
        np.where(frame.valid, frame.image, np.median(frame.image[frame.valid])).astype(np.float32),
        (0, 0), max(4, radius / north) * 2,
    )
    img = np.where(frame.valid, (frame.image - normal) / np.maximum(1, normal), 0).astype(np.float32)
    valid = cv2.erode(frame.valid.astype(np.uint8), np.ones(kernel.shape, dtype=np.uint8)).astype(bool)
    pad = kernel.shape[0] // 2
    score = np.pad(cv2.matchTemplate(img, kernel, cv2.TM_CCOEFF_NORMED), pad)
    amp = cv2.filter2D(img, -1, kernel / np.abs(kernel).sum())
    score[~valid] = 0
    amp[~valid] = 0
    return score, amp, valid


def detect(reference, repeat, threshold, max_candidates):
    height, width = reference.image.shape
    best = np.zeros((height, width), np.float32)
    sizes = np.zeros((height, width), np.uint8)
    registration_tolerance = np.ones((5, 5), dtype=np.uint8)
    for diameter in range(5, 13):
        a, aamp, av = response(reference, diameter)
        b, bamp, bv = response(repeat, diameter)
        b = cv2.dilate(np.maximum(0, b) * (bamp > 0.003), registration_tolerance)
        score = np.sqrt(np.maximum(0, a) * b)
        score[~(av & bv) | (aamp < 0.003)] = 0
        improved = score > best
        best[improved], sizes[improved] = score[improved], diameter
    peaks = (best >= threshold) & (best == maximum_filter(best, size=13))
    ys, xs = np.where(peaks)
    sort = np.argsort(best[ys, xs])[::-1]
    print("Crater-like detections over threshold:", len(sort), flush=True)
    return [(int(xs[i]), int(ys[i]), int(sizes[ys[i], xs[i]]), float(best[ys[i], xs[i]]))
            for i in sort[:max_candidates]], len(sort)


def display_chip(frame, x, y, radius=36):
    crop = frame.image[y-radius:y+radius+1, x-radius:x+radius+1]
    canvas = np.zeros((2*radius+1, 2*radius+1), dtype=np.uint8)
    if crop.shape == canvas.shape and np.isfinite(crop).any():
        good = np.isfinite(crop)
        low, high = np.percentile(crop[good], [2, 98])
        canvas[good] = np.clip((crop[good] - low) * 255 / max(high-low, 1e-6), 0, 255).astype(np.uint8)
    return Image.fromarray(canvas).resize((150, 150), Image.Resampling.NEAREST)


def montage(reference, aligned, rows, output):
    frames = [reference, *aligned]
    step_x, step_y = 164, 173
    sheet = Image.new("RGB", (step_x * len(frames) + 240, step_y * len(rows) + 36), "#141414")
    draw = ImageDraw.Draw(sheet)
    for j, f in enumerate(frames):
        prop = f.feature["properties"]
        draw.text((240 + step_x*j, 5), f"{f.name}\nSun elevation {90-prop['incidence_angle']:.1f} deg", fill="white")
    for i, (x, y, d, score) in enumerate(rows):
        lon, lat = reference.lon + reference.deg*x, reference.lat - reference.deg*y
        top = 36 + step_y * i
        draw.text((8, top+20), f"{i+1:02d}   {lat:.6f} N, {-lon:.6f} W\nApprox. size {d} m\nCrater score {score:.3f}", fill="white")
        for j, f in enumerate(frames):
            xx = 240 + step_x*j
            sheet.paste(display_chip(f, x, y), (xx, top))
            cx, cy = xx+75, top+75
            segments = [((cx-18,cy),(cx-10,cy)),((cx+10,cy),(cx+18,cy)),
                        ((cx,cy-18),(cx,cy-10)),((cx,cy+10),(cx,cy+18))]
            for a,b in segments:
                draw.line((a,b), fill="#8ae5e6")
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("repeat")
    parser.add_argument("other", nargs="*")
    parser.add_argument("--suffix", default="")
    parser.add_argument("--threshold", type=float, default=0.59)
    parser.add_argument("--top", type=int, default=2000)
    parser.add_argument("--label", default="pilot")
    args = parser.parse_args()
    frames = [load(next(FRAMES.glob(f"{name}*{args.suffix}.npz")))
              for name in (args.reference, args.repeat, *args.other)]
    reference = frames[0]
    aligned = [align_to(reference, item) for item in frames[1:]]
    if aligned[0] is None:
        raise RuntimeError("Failed to register the independent search image")
    rows, total = detect(reference, aligned[0], args.threshold, args.top)
    work = ROOT / "results"
    work.mkdir(exist_ok=True)
    cover = (reference.valid & aligned[0].valid).sum() * reference.deg**2 * METERS_PER_LAT * METERS_PER_LON / 1e6
    summary = {"frames": [f.name for f in frames], "paired_area_km2": cover,
               "total_detections": total, "saved_detections": len(rows), "threshold": args.threshold}
    print(summary, flush=True)
    (work / f"{args.label}-summary.json").write_text(json.dumps(summary, indent=2))
    with (work / f"{args.label}-craters.csv").open("w", newline="") as handle:
        csv_writer = csv.writer(handle)
        csv_writer.writerow(["row", "x", "y", "lat_n", "lon_e", "size_m_estimate", "score"])
        for i,(x,y,d,s) in enumerate(rows,1):
            csv_writer.writerow([i,x,y,reference.lat-reference.deg*y,reference.lon+reference.deg*x,d,s])
    montage(reference, [f for f in aligned if f is not None], rows[:30], work / f"{args.label}-montage.png")


if __name__ == "__main__":
    main()
