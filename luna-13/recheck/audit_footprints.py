"""Recompute nominal LROC coverage from the saved QuickMap footprint inventory."""

import argparse
import json
from pathlib import Path

from pyproj import CRS, Transformer
from shapely import transform
from shapely.geometry import Point, shape
from shapely.ops import unary_union


CENTERS = ((297.95, 18.87), (297.92, 19.0))
RADII_KM = (10, 25, 50)
RESOLUTION_LIMITS = (0.4, 0.45, 0.48, 0.5, 0.6, 0.8, 1.0)
MOON_RADIUS = 1737400


def audit(features, lon, lat):
    globe = f"+R={MOON_RADIUS}"
    source = CRS.from_proj4(f"+proj=longlat {globe} +no_defs")
    local = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} {globe} +units=m")
    project = Transformer.from_crs(source, local, always_xy=True).transform
    footprints = []
    for feature in features:
        properties = feature["properties"]
        if feature["geometry"] is None or properties.get("resolution") is None:
            continue
        polygon = transform(shape(feature["geometry"]), project, interleaved=False)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_empty:
            footprints.append((properties["resolution"], properties["product_id"], polygon))
    footprints.sort(key=lambda row: row[:2])
    center = Point(0, 0)
    print(f"Center {lat:.2f}° N, {360-lon:.2f}° W")
    point = [(resolution, name) for resolution, name, polygon in footprints if polygon.covers(center)]
    print("At center:", len(point), point[:1])
    for radius in RADII_KM:
        disk = center.buffer(radius * 1000, quad_segs=256)
        local_footprints = [
            (resolution, name, polygon.intersection(disk))
            for resolution, name, polygon in footprints if polygon.intersects(disk)
        ]
        coverage = {}
        for limit in RESOLUTION_LIMITS:
            polygons = [polygon for resolution, _, polygon in local_footprints if resolution < limit]
            coverage[limit] = round(unary_union(polygons).area / disk.area, 4)
        print(f"{radius} km: {len(local_footprints)} footprints, "
              f"best {local_footprints[0][:2]}, cover {coverage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("footprint_snapshot", type=Path)
    args = parser.parse_args()
    features = json.loads(args.footprint_snapshot.read_text(encoding="utf-8"))["features"]
    print(f"{len(features)} features in the snapshot")
    for lon, lat in CENTERS:
        audit(features, lon, lat)


if __name__ == "__main__":
    main()
