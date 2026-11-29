"""Compute repeat HiRISE coverage around the Mars 6 nominal site."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from itertools import combinations
import json
import math
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import urlopen

from shapely import from_wkt
from shapely.affinity import scale, translate
from shapely.geometry import Point, mapping, shape
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
JULY = "ESP_093497_1560"
OLDER_PAIR = ("ESP_037703_1560", "ESP_056982_1560")
GROMOV = Point(340.5606782, -23.8228157)
USGS_ITEMS = (*OLDER_PAIR, "ESP_053329_1560", "PSP_003894_1560", JULY)
STAC_ITEMS = ("https://stac.astrogeology.usgs.gov/api/collections/"
              "mro_hirise_uncontrolled_observations/items/")
NOMINAL = Point(340.58, -23.90)
HISTORICAL = Point(360 - (19 + 25 / 60), -(23 + 54 / 60))
KM_PER_DEGREE_N = math.radians(3393.84)
KM_PER_DEGREE_E = KM_PER_DEGREE_N * math.cos(math.radians(NOMINAL.y))
REGION = {"westlon": 339.3, "eastlon": 342.1, "minlat": -24.65, "maxlat": -21.7}
ODE_PRODUCTS = ("RDRV11", "RDR4")
ID_PATTERN = re.compile(r"\b(?:ESP|PSP)_\d{6}_\d{4}\b")
KEYWORD_URL = (
    "https://www.uahirise.org/results.php?keyword=%22Mars+6%22"
    "&order=release_date&submit=Search"
)


def catalog_url(product_type: str) -> str:
    parameters = {
        "query": "product", "results": "mpg", "output": "JSON", "limit": 1000,
        "target": "mars", "ihid": "MRO", "iid": "HIRISE", "pt": product_type, **REGION
    }
    return "https://oderest.rsl.wustl.edu/live2/?" + urlencode(parameters)


def local_km(geometry):
    origin = translate(geometry, xoff=-NOMINAL.x, yoff=-NOMINAL.y)
    return scale(origin, xfact=KM_PER_DEGREE_E, yfact=KM_PER_DEGREE_N, origin=(0, 0))


def read_snapshot(filename: str, url: str, refresh: bool) -> str:
    path = INPUTS / filename
    if refresh or not path.exists():
        with urlopen(url, timeout=30) as response:
            data = response.read()
        INPUTS.mkdir(exist_ok=True)
        path.write_bytes(data)
    return path.read_text(encoding="utf-8")


def load_ode(refresh: bool) -> tuple[dict[str, dict], dict[str, str]]:
    rows = {}
    receipt_times = {}
    for product_type in ODE_PRODUCTS:
        receipt = read_snapshot(f"ode_{product_type}.json", catalog_url(product_type), refresh)
        archive = json.loads(receipt)["ODEResults"]
        receipt_times[product_type] = archive["QuerySummary"]["Date"]
        products = archive["Products"]["Product"]
        if len(products) == 1000:
            raise ValueError("The ODE response reached the result limit. Page the query.")
        for product in products:
            product_id = product["pdsid"].upper()
            if product_id.endswith("_RED"):
                rows[product_id.removesuffix("_RED")] = product
    return rows, receipt_times


def summarize_sizes(circle_radius: float, geometry_km: dict, rows: dict) -> dict:
    circle = Point(0, 0).buffer(circle_radius, quad_segs=256)
    selected = {obs_id: g.intersection(circle) for obs_id, g in geometry_km.items()
                if g.intersects(circle)}
    sharp = {obs_id: g for obs_id, g in selected.items()
             if rows[obs_id]["projected_m_per_pixel"] <= 0.25}
    double_coverage = [a.intersection(b) for a, b in combinations(sharp.values(), 2)]
    return {
        "radius_km": circle_radius,
        "circle_km2": circle.area,
        "any_coverage_km2": unary_union(list(selected.values())).area,
        "quarter_meter_coverage_km2": unary_union(list(sharp.values())).area,
        "repeat_quarter_meter_coverage_km2": unary_union(double_coverage).area,
        "frame_count": len(selected),
        "quarter_meter_frame_count": len(sharp),
    }


def write_json(path: Path, contents) -> None:
    path.write_text(json.dumps(contents, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def geojson_feature(geometry, properties: dict) -> dict:
    # Signed, positive-east longitude is easier to load in mapping software.
    signed = translate(geometry, xoff=-360)
    return {"type": "Feature", "geometry": mapping(signed), "properties": properties}


def draw_map(geometry_km: dict, rows: dict, repeat, july_box, target_path: Path) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.patches import Circle, Patch
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(figsize=(10.6, 8.5))
    fig.subplots_adjust(left=.10, right=.98, top=.93, bottom=.13)
    window = Point(0, 0).buffer(38)
    for obs_id, geometry in geometry_km.items():
        if obs_id == JULY or obs_id in OLDER_PAIR or not window.intersects(geometry):
            continue
        x, y = geometry.exterior.xy
        half_meter = rows[obs_id]["projected_m_per_pixel"] > 0.25
        face = "#A8B3BE" if half_meter else "#667F9C"
        axes.fill(x, y, facecolor=face, edgecolor=face,
                  alpha=0.15 if half_meter else 0.25, linewidth=0.9)
    for obs_id, edge in zip(OLDER_PAIR, ["#3164A1", "#114D53"]):
        x, y = geometry_km[obs_id].exterior.xy
        axes.fill(x, y, facecolor="none", edgecolor=edge, linewidth=1.9)
    x, y = repeat.exterior.xy
    axes.fill(x, y, facecolor="#357E87", edgecolor="none", alpha=0.48)
    x, y = july_box.exterior.xy
    axes.plot(x, y, color="#A84B25", linewidth=1, alpha=.66, linestyle=":")
    for part in geometry_km[JULY].geoms:
        x, y = part.exterior.xy
        axes.fill(x, y, facecolor="#F2A265", edgecolor="#A84B25",
                  alpha=0.80, linewidth=.75)
    axes.add_patch(Circle((0, 0), 15, fill=False, edgecolor="#777D81",
                          linewidth=0.9, ls="--"))
    axes.scatter(0, 0, s=26, c="#242627", marker="o", zorder=5)
    axes.annotate("Reported Mars 6 coordinates", (0, 0), (17, -11),
                  textcoords="offset points", fontsize=10, zorder=6)
    gromov = local_km(GROMOV)
    axes.scatter(gromov.x, gromov.y, s=35, c="#773F76", marker="D", zorder=5)
    axes.annotate("Gromov candidate", (gromov.x, gromov.y), (-105, -14),
                  textcoords="offset points", fontsize=10, color="#462649",
                  arrowprops={"arrowstyle": "-", "color": "#773F76"})
    axes.annotate("2026 July 7 frame", geometry_km[JULY].centroid.coords[0],
                  (35, 27), textcoords="offset points", fontsize=10,
                  arrowprops={"arrowstyle": "-", "color": "#A84B25"})
    axes.annotate("33.0 km² of shared 0.25 m coverage", repeat.centroid.coords[0],
                  (-37, 52), textcoords="offset points", fontsize=10,
                  arrowprops={"arrowstyle": "-", "color": "#114D53"})
    handles = [
        Patch(facecolor="#F2A265", edgecolor="#A84B25",
              label="ESP_093497_1560 image footprint"),
        Line2D([], [], color="#3164A1", lw=2, label=OLDER_PAIR[0]),
        Line2D([], [], color="#114D53", lw=2, label=OLDER_PAIR[1]),
        Patch(color="#667F9C", alpha=.25, label="Other 0.25 m images"),
        Patch(color="#A8B3BE", alpha=.22, label="Other 0.50 m images"),
        Line2D([], [], color="#777D81", lw=.9, ls="--", label="Illustrative 15 km radius"),
    ]
    axes.legend(handles=handles, loc="lower left", frameon=True, fontsize=9)
    axes.set(xlim=(-26, 31), ylim=(-24, 28), aspect="equal",
             xlabel="East of reported coordinates (km)",
             ylabel="North of reported coordinates (km)")
    axes.set_title("HiRISE coverage around the reported Mars 6 site",
                   loc="left", fontsize=15, weight="bold")
    axes.grid(alpha=.15)
    fig.text(.51, .022, "Footprints from NASA PDS Geosciences Node ODE and USGS Astrogeology. "
             "The 15 km radius is illustrative.", ha="center",
             va="bottom", fontsize=8, color="#4E5358")
    fig.savefig(target_path, dpi=170)
    plt.close(fig)


def calculate(refresh: bool, make_figure: bool) -> dict:
    source_rows, receipt_times = load_ode(refresh)
    search_html = read_snapshot("keyword.html", KEYWORD_URL, refresh)
    keyword_hits = set(ID_PATTERN.findall(search_html))
    position_km = local_km(NOMINAL)
    footprints = {obs_id: from_wkt(row["Footprint_geometry"])
                  for obs_id, row in source_rows.items()}
    july_box = footprints[JULY]
    for obs_id in USGS_ITEMS:
        receipt = read_snapshot(f"{obs_id}_usgs.json", STAC_ITEMS + obs_id + "_RED", refresh)
        geojson = json.loads(receipt)["geometry"]
        footprints[obs_id] = translate(shape(geojson), xoff=360)
    geometry_km = {obs_id: local_km(geometry)
                   for obs_id, geometry in footprints.items()}
    july_km = geometry_km[JULY]
    july_box_km = local_km(july_box)
    gromov_km = local_km(GROMOV)
    rows = {}
    for obs_id, row in source_rows.items():
        geometry = geometry_km[obs_id]
        scale_field = "Map_scale" if row["pt"] == "RDRV11" else "Map_resolution"
        rows[obs_id] = {
            "observation_id": obs_id,
            "archive_product_type": row["pt"],
            "observation_utc": row["Observation_time"],
            "description": row["Comment"],
            "mars_6_keyword_hit": obs_id in keyword_hits,
            "projected_m_per_pixel": float(row[scale_field]),
            "incidence_deg": float(row["Incidence_angle"]),
            "emission_deg": float(row["Emission_angle"]),
            "phase_deg": float(row["Phase_angle"]),
            "solar_longitude_deg": float(row["Solar_longitude"]),
            "footprint_source": ("USGS Astrogeology STAC" if obs_id in USGS_ITEMS
                                 else row["Footprint_souce"]),
            "ode_footprint_source": row["Footprint_souce"],
            "footprint_km2": geometry.area,
            "bounds_lon_e_lat": footprints[obs_id].bounds,
            "contains_nominal_site": geometry.covers(position_km),
            "contains_23d54m_s_19d25m_w": footprints[obs_id].covers(HISTORICAL),
            "distance_from_nominal_km": geometry.distance(position_km),
            "contains_gromov_candidate": geometry.covers(gromov_km),
            "distance_from_gromov_km": geometry.distance(gromov_km),
            "distance_from_gromov_to_footprint_edge_km": geometry.boundary.distance(gromov_km),
            "distance_from_july_bbox_km": geometry.distance(july_box_km),
            "overlap_with_july_bbox_km2": geometry.intersection(july_box_km).area,
            "distance_from_july_valid_pixels_km": geometry.distance(july_km),
            "overlap_with_july_valid_pixels_km2": geometry.intersection(july_km).area,
            "uahirise_link": f"https://www.uahirise.org/{obs_id}",
            "pds_label_link": row["LabelURL"],
        }

    priority_circle = position_km.buffer(15, quad_segs=256)
    quarter_meter_views = {obs_id: g.intersection(priority_circle)
                           for obs_id, g in geometry_km.items()
                           if rows[obs_id]["projected_m_per_pixel"] <= 0.25
                           and g.intersects(priority_circle)}
    repeat_pairs = []
    for (a_id, a), (b_id, b) in combinations(quarter_meter_views.items(), 2):
        common = a.intersection(b)
        if common.area > 0:
            repeat_pairs.append({
                "observation_ids": [a_id, b_id],
                "area_within_15_km_km2": common.area,
                "incidence_difference_deg": abs(rows[a_id]["incidence_deg"]
                                                - rows[b_id]["incidence_deg"]),
            })
    repeat_pairs.sort(key=lambda record: -record["area_within_15_km_km2"])
    overlap = footprints[OLDER_PAIR[0]].intersection(footprints[OLDER_PAIR[1]])
    overlap_km = local_km(overlap)
    report = {
        "ode_spatial_query": REGION,
        "ode_snapshot_dates_returned_by_server": receipt_times,
        "nominal_site_lon_e_lat": [NOMINAL.x, NOMINAL.y],
        "historical_site_lon_e_lat": [HISTORICAL.x, HISTORICAL.y],
        "gromov_candidate_lon_e_lat": [GROMOV.x, GROMOV.y],
        "july_bbox_km2": july_box_km.area,
        "july_valid_pixels_footprint_km2": july_km.area,
        "mars_6_keyword_results": len(keyword_hits),
        "mars_6_keyword_hits_missing_from_ode_results": sorted(keyword_hits.difference(rows)),
        "observation_count": len(rows),
        "observations": sorted(rows.values(),
                               key=lambda row: (row["distance_from_july_valid_pixels_km"],
                                                row["observation_id"])),
        "nominal_best_overlap": {
            "observation_ids": list(OLDER_PAIR),
            "area_km2": overlap_km.area,
            "vertices_lon_e_lat": list(overlap.exterior.coords),
            "nominal_site_distance_into_overlap_km": overlap_km.boundary.distance(position_km),
        },
        "coverage_within_circles": [summarize_sizes(radius, geometry_km, rows)
                                    for radius in [5, 10, 15, 25, 50]],
        "quarter_meter_repeat_pairs_within_15_km": repeat_pairs,
    }
    write_json(ROOT / "coverage_results.json", report)
    features = [geojson_feature(footprints[obs_id], row) for obs_id, row in rows.items()]
    features.append(geojson_feature(overlap, {"role": "best_repeat_overlap", "ids": OLDER_PAIR}))
    features.append(geojson_feature(NOMINAL, {"role": "reported_landing_coordinates"}))
    features.append(geojson_feature(GROMOV, {"role": "historical_gromov_candidate"}))
    features.append(geojson_feature(july_box, {"role": "july_pds_label_bounding_box"}))
    write_json(ROOT / "coverage.geojson",
               {"type": "FeatureCollection", "planet": "Mars",
                "coordinate_convention": "planetocentric latitude, signed east longitude",
                "features": features})
    if make_figure:
        draw_map(geometry_km, rows, overlap_km, july_box_km, ROOT / "coverage.png")
    return report


def main(args: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="refresh the official catalog snapshots")
    parser.add_argument("--plot", action="store_true", help="write a coverage map with Matplotlib")
    options = parser.parse_args(args)
    report = calculate(options.refresh, options.plot)
    print(f"Computed {report['observation_count']} HiRISE RED footprints.")
    print("Reported landing coordinates lie in these frames:")
    for row in report["observations"]:
        if row["contains_nominal_site"]:
            print(row["observation_id"], row["projected_m_per_pixel"], "m/px")
    july_repeat = [row["observation_id"] for row in report["observations"]
                   if row["observation_id"] != JULY and row["overlap_with_july_bbox_km2"] > 0]
    print(f"Other images intersecting July rectangle: {july_repeat}")
    print(f"Best nominal overlap: {report['nominal_best_overlap']['area_km2']:.2f} square km")


if __name__ == "__main__":
    main()

