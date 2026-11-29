"""Compare projected locations of Kumani land footprints across known episodes."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window
from scipy.ndimage import label

from screen import FOLDER, search, signed


TARGETS = {
    "kumani": (49.58986, 39.56667),
    "sangi-control": (49.58308, 39.757385),
    "dashli-control": (49.71194, 39.62028),
}
DAYS = (
    "1987-07-05", "1988-06-05", "1988-06-13", "1988-06-21", "1988-06-29",
    "1988-07-07", "1988-07-15", "1988-07-23", "1988-07-31", "1988-08-08",
    "1993-03-31", "1993-05-18", "1993-06-19", "1993-08-06", "1994-06-06",
    "2001-03-21", "2001-06-25", "2001-09-13", "2023-02-14", "2024-12-25",
)
HALF = 60
SCENE_PREFERENCE = {
    "2023-02-14": "LC08_L2SP_166032_20230214_02_T1",
    "2024-12-25": "LC09_L2SP_166032_20241225_02_T1",
}


def crop(item, target, out):
    path = out / f"{target}_{item['id']}.npz"
    if path.exists():
        return path
    bands = {}
    lon, lat = TARGETS[target]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT=20):
        for name in ("nir08", "swir16", "qa_pixel", "red", "green", "blue"):
            with rasterio.open(signed(item["assets"][name]["href"])) as ds:
                x, y = transform("EPSG:4326", ds.crs, [lon], [lat])
                row, col = ds.index(x[0], y[0])
                extent = Window(col - HALF, row - HALF, 2 * HALF + 1, 2 * HALF + 1)
                projection = ds.crs.to_epsg()
                affine = list(ds.window_transform(extent))[:6]
                bands[name] = ds.read(1, window=extent, boundless=True)
    np.savez_compressed(path, crs=projection, affine=affine, **bands)
    return path


def groups(path):
    result = []
    source = np.load(path)
    nir = source["nir08"] * .0000275 - .2
    swir = source["swir16"] * .0000275 - .2
    qa = source["qa_pixel"]
    affine = rasterio.Affine(*source["affine"])
    crs = f"EPSG:{int(source['crs'])}"
    for threshold in (.045, .065, .085, .105):
        # Retain bright texture regardless of QA cloud flag to diagnose
        # possible land mistaken for clouds. Visual review is required.
        classification = (nir > threshold) & (swir > threshold)
        labeled, totals = label(classification)
        masses = np.bincount(labeled.ravel(), minlength=totals + 1)
        masses[0] = 0
        for group in np.argsort(masses)[-6:][::-1]:
            if masses[group] < 4:
                break
            rows, cols = np.where(labeled == group)
            x, y = affine * (np.mean(cols) + .5, np.mean(rows) + .5)
            lon, lat = transform(crs, "EPSG:4326", [x], [y])
            result.append({
                "threshold": threshold, "pixels": int(masses[group]),
                "easting": x, "northing": y, "lon": lon[0], "lat": lat[0],
                "qa_cloud_fraction": float(np.mean((qa[labeled == group] & 8) != 0)),
            })
    return result


def scenes_for_day(day):
    options = list(search(*TARGETS["kumani"], day, day))
    if not options:
        return None
    preference = SCENE_PREFERENCE.get(day)
    return next(
        (item for item in options if item["id"] == preference),
        min(options, key=lambda item: item["properties"]["eo:cloud_cover"]),
    )


def main():
    out = FOLDER / "centroid_windows"
    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        scenes = {day: item for day, item in zip(DAYS, pool.map(scenes_for_day, DAYS), strict=True)
                  if item is not None}
    signed(next(iter(scenes.values()))["assets"]["nir08"]["href"])
    results = {}
    args = [(day, item, target) for day, item in scenes.items()
            for target in (TARGETS if day in {"1988-06-21", "1993-05-18", "1993-08-06", "2001-03-21", "2023-02-14"}
                           else ("kumani",))]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [(day, target, pool.submit(crop, item, target, out))
                   for day, item, target in args]
        for day, target, future in futures:
            path = future.result()
            results[path.stem] = groups(path)
            print(day, target, len(results[path.stem]), flush=True)
    (FOLDER / "centroids.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
