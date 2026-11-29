"""Check the 1988 bright target against repeat Landsat imagery and thermal data."""

import json

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

from centroids import FOLDER, HALF, TARGETS, scenes_for_day, signed


DAYS = ("1988-06-13", "1988-06-21", "1988-07-15", "1988-07-31",
        "1993-05-18", "1993-08-06", "2001-03-21", "2023-02-14")
CANDIDATE = (-460, 390)
BOX_METERS = 1150


def thermal(item):
    name = "lwir" if "lwir" in item["assets"] else "lwir11"
    path = FOLDER / "centroid_windows" / f"thermal_{item['id']}.npz"
    if path.exists():
        return np.load(path)
    bands = {}
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT=20):
        for key in (name, "trad"):
            band = item["assets"][key]
            with rasterio.open(signed(band["href"])) as ds:
                lon0, lat0 = TARGETS["kumani"]
                x, y = transform("EPSG:4326", ds.crs, [lon0], [lat0])
                row, col = ds.index(x[0], y[0])
                w = Window(col - HALF, row - HALF, 2 * HALF + 1, 2 * HALF + 1)
                pixels = ds.read(1, window=w, boundless=True).astype(float)
            spec = band["raster:bands"][0]
            pixels[pixels == spec.get("nodata")] = np.nan
            bands[key if key == "trad" else "temperature"] = (
                pixels * spec.get("scale", 1) + spec.get("offset", 0)
            )
    np.savez_compressed(path, **bands)
    return bands


def clip(item, out):
    data = np.load(FOLDER / "centroid_windows" / f"kumani_{item['id']}.npz")
    crs = f"EPSG:{int(data['crs'])}"
    affine = rasterio.Affine(*data["affine"])
    x0, y0 = transform("EPSG:4326", crs, [TARGETS["kumani"][0]], [TARGETS["kumani"][1]])
    # A local map around the site, coordinates in meters relative to the target point.
    x0, y0 = x0[0], y0[0]
    x, y = np.meshgrid(np.arange(2 * HALF + 1) + .5, np.arange(2 * HALF + 1) + .5)
    xx, yy = affine * (x, y)
    dx, dy = xx - x0, yy - y0
    extent = (dx[0, 0] - 15, dx[0, -1] + 15, dy[-1, 0] - 15, dy[0, 0] + 15)
    rad = np.hypot(dx - 410, dy + 400)
    f = thermal(item)
    optic = np.dstack([data[b] * .0000275 - .2 for b in ("red", "green", "blue")])
    rgb = np.clip((optic + .008) / .28, 0, 1) ** .67
    nir = data["nir08"] * .0000275 - .2
    swir = data["swir16"] * .0000275 - .2
    ratio = f["trad"]
    report = {
        "id": item["id"],
        "eastern_cluster_peak_swir": round(float(np.max(swir[rad < 210])), 4),
        "eastern_cluster_median_radiance": median_or_none(ratio[rad < 110]),
        "local_water_median_radiance": median_or_none(ratio[(rad >= 300) & (rad <= 575)]),
        "eastern_cluster_median_temperature": median_or_none(f["temperature"][rad < 110]),
        "local_water_median_temperature": median_or_none(f["temperature"][(rad >= 300) & (rad <= 575)]),
    }
    for i, (arr, kwargs) in enumerate([
        (rgb, {}),
        (swir, {"cmap": "gray", "vmin": 0, "vmax": .27}),
        (ratio - np.nanmedian(ratio[(rad >= 300) & (rad <= 575)]),
         {"cmap": "coolwarm", "vmin": -1.45, "vmax": 1.45}),
    ]):
        out[i].imshow(arr, extent=extent, interpolation="nearest", **kwargs)
        out[i].scatter(410, -400, s=110, facecolors="none", edgecolors="#00edad", linewidths=.7)
        out[i].set(xlim=(-BOX_METERS, BOX_METERS), ylim=(-BOX_METERS, BOX_METERS), xticks=[], yticks=[])
    return report


def median_or_none(values):
    return round(float(np.nanmedian(values)), 3) if np.isfinite(values).any() else None


def main():
    items = [(day, scenes_for_day(day)) for day in DAYS]
    figure, axes = plt.subplots(3, len(items), figsize=(16.2, 6.4), squeeze=False)
    report = []
    for i, (day, item) in enumerate(items):
        report.append(clip(item, axes[:, i]))
        axes[0, i].set_title(day, fontsize=10, pad=6)
        print(json.dumps(report[-1]), flush=True)
    axes[0, 0].set_ylabel("Visible")
    axes[1, 0].set_ylabel("Shortwave infrared")
    axes[2, 0].set_ylabel("Thermal radiance\nrelative to local water")
    figure.suptitle("Kumani Bank — comparing the June 1988 candidate to confirmed islands", y=.99)
    figure.tight_layout()
    figure.savefig(FOLDER / "kumani-1988-audit.png", dpi=145)
    (FOLDER / "kumani-1988-thermal.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
