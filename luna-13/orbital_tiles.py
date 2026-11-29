"""Fetch map-projected LROC cutouts and retain their pixel georeferencing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct
import threading
import time

import numpy as np
import requests
from shapely.geometry import Polygon, box


ROOT = Path(__file__).resolve().parent
TILES = ROOT / "tiles"
FRAMES = ROOT / "frames"
MOON_RADIUS = 1_737_400
NOMINAL_LON = -62.05
NOMINAL_LAT = 18.87
METERS_PER_LAT = math.radians(1) * MOON_RADIUS
METERS_PER_LON = METERS_PER_LAT * math.cos(math.radians(NOMINAL_LAT))
_local = threading.local()


def session():
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers["User-Agent"] = "Luna13 archival image research"
    return _local.session


def feature_id(feature):
    return feature["properties"]["product_id"]


def feature_polygon(feature):
    return Polygon([((x + 180) % 360 - 180, y) for x, y in feature["geometry"]["coordinates"][0]])


def read_tile(blob, size):
    width, height, _ = struct.unpack_from("<IIB", blob)
    if width != size or height != size or len(blob) != 9 + 4 * size**2:
        raise ValueError(f"Unexpected tile dimensions: {width}x{height}, {len(blob)} bytes")
    return np.frombuffer(blob, dtype="<f4", offset=9).reshape(size, size)


def get_tile(feature, z, size, x, y):
    key = TILES / feature_id(feature) / f"{z}-{size}-{x}-{y}.flt"
    if key.exists():
        return read_tile(key.read_bytes(), size)
    template = feature["tile_url_template"].replace("size=256", f"size={size}")
    url = template.format(bodyview="lunar-fulleqc", z=z, x=x, y=y)
    for attempt in range(3):
        try:
            response = session().get(url, timeout=(8, 25))
            response.raise_for_status()
            data = read_tile(response.content, size)
            key.write_bytes(response.content)
            return data
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def frame_for(feature, region, z, size, workers):
    name = feature_id(feature)
    output = FRAMES / f"{name}-{z}-{size}-{region[0]:.6f}-{region[1]:.6f}.npz"
    if output.exists():
        print(output.name, "cached", flush=True)
        return output
    (TILES / name).mkdir(parents=True, exist_ok=True)
    FRAMES.mkdir(parents=True, exist_ok=True)
    step = 360 / 2**z
    deg = step / size
    w, s, e, n = region
    left, right = [int(math.floor((lon + 180) / deg)) for lon in (w, e)]
    top, bottom = [int(math.floor((90 - lat) / deg)) for lat in (n, s)]
    footprint = feature_polygon(feature).buffer(0.006)
    tile_list = []
    for y in range(top // size, bottom // size + 1):
        for x in range(left // size, right // size + 1):
            tile = box(-180 + x * step, 90 - (y + 1) * step, -180 + (x + 1) * step, 90 - y * step)
            if tile.intersects(footprint):
                tile_list.append((x, y))
    image = np.full((bottom - top + 1, right - left + 1), np.nan, dtype=np.float32)
    print(name, f"fetching {len(tile_list)} tiles", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future = [(x, y, pool.submit(get_tile, feature, z, size, x, y)) for x, y in tile_list]
        for x, y, result in future:
            a = result.result()
            ox, oy = x * size - left, y * size - top
            x0, y0 = max(0, ox), max(0, oy)
            x1, y1 = min(image.shape[1], ox + size), min(image.shape[0], oy + size)
            image[y0:y1, x0:x1] = a[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    valid = np.isfinite(image)
    image[~valid] = np.nan
    print(name, image.shape, f"{100 * valid.mean():.1f}% valid", flush=True)
    np.savez(output, image=image, lon=-180 + (left + 0.5) * deg,
             lat=90 - (top + 0.5) * deg, deg=deg, feature=json.dumps(feature))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="+")
    parser.add_argument("--half-km", default=0.8, type=float)
    parser.add_argument("--zoom", default=15, type=int)
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--workers", default=5, type=int)
    parser.add_argument("--lat", default=NOMINAL_LAT, type=float)
    parser.add_argument("--lon", default=NOMINAL_LON, type=float)
    args = parser.parse_args()
    source = json.loads((ROOT / "qm-survey.json").read_text())["features"]
    features = {feature_id(feature): feature for feature in source}
    dx = args.half_km * 1000 / (METERS_PER_LAT * math.cos(math.radians(args.lat)))
    dy = args.half_km * 1000 / METERS_PER_LAT
    region = (args.lon - dx, args.lat - dy, args.lon + dx, args.lat + dy)
    for product in args.frames:
        frame_for(features[product], region, args.zoom, args.size, args.workers)


if __name__ == "__main__":
    main()
