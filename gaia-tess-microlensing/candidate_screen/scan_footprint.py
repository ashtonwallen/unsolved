
"""Cross-match public Gaia alerts with TESS FFI live intervals.

Run with CPython 3.12, install tess-point and scipy in sibling deps.
Inputs: Gaia alerts.csv as gaia, NASA policy PS TAP CSV as known,
MIT TESS_FFI_observation_times.csv as times. See provenance.json.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from math import cos, radians, hypot
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "deps"))
import numpy as np
from tess_stars2px import tess_stars2px_function_entry

MIN_DATE = "2018-07-01"
MIN_SECTOR = 1
DAY = 86400
JD_EPOCH = 2440587.5
ALERT_WINDOW = 75
GAIA_BASE_URL = "https://gsaweb.ast.cam.ac.uk/alerts/alert/"
KNOWN_ALIASES = {"Gaia23bra": "Gaia23braL b", "Gaia22dkv": "Gaia22dkvL b"}

def jd(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() / DAY + JD_EPOCH

def read_rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return [{k.strip("# "): (v or "").strip() for k, v in row.items() if k is not None}
                for row in csv.DictReader(stream, skipinitialspace=True)]

def tier(row):
    text = row["Comment"].lower()
    kind = row["Class"].upper()
    if "microlens" in text or kind == "ULENS":
        return "microlens"
    if kind != "UNKNOWN":
        return None
    if re.search(r"gal[. ]*plane", text) and re.search(r"ris(e|ing)|brighten|bright", text):
        return "generic"
    return None

def near_known(event, planets):
    name = event["Name"]
    alias = KNOWN_ALIASES.get(name)
    if alias:
        return alias
    for p in planets:
        if event["TNSid"] and event["TNSid"] in p["pl_name"]:
            return p["pl_name"]
        try:
            dx = (float(p["ra"]) - event["ra"]) * cos(radians(event["dec"]))
            dy = float(p["dec"]) - event["dec"]
        except ValueError:
            continue
        if hypot(dx, dy) * 3600 < 5:
            return p["pl_name"]
    return ""

def distance_to_intervals(t, intervals):
    return min(max(a - t, t - b, 0) for a, b in intervals)

def main():
    catalog = read_rows("gaia")
    obs_windows = defaultdict(list)
    for row in read_rows("times"):
        try:
            sector = int(row["Sector"])
            a = jd(row["Start Time"])
            b = jd(row["End Time"])
        except ValueError:
            continue
        if b > a:
            obs_windows[sector].append((a, b))

    rows = []
    for event in catalog:
        if event["Date"] < MIN_DATE:
            continue
        kind = tier(event)
        if kind is None:
            continue
        event.update(tier=kind, ra=float(event["RaDeg"]), dec=float(event["DecDeg"]), trigger=jd(event["Date"]))
        rows.append(event)

    planets = read_rows("known")
    print("catalog", len(catalog), "targets", len(rows),
          "microlens", sum(x["tier"]=="microlens" for x in rows),
          "generic", sum(x["tier"]=="generic" for x in rows), "known archive", len(planets), flush=True)
    matches = defaultdict(list)
    for sector, intervals in sorted(obs_windows.items()):
        if sector < MIN_SECTOR:
            continue
        subset = [i for i, e in enumerate(rows)
                  if distance_to_intervals(e["trigger"], intervals) <= ALERT_WINDOW]
        if not subset:
            continue
        IDs, _, _, Sec, Cam, CCD, Col, Row, _ = tess_stars2px_function_entry(
            subset, [rows[i]["ra"] for i in subset], [rows[i]["dec"] for i in subset],
            trySector=sector,
        )
        for i, sec, cam, ccd, col, row in zip(IDs, Sec, Cam, CCD, Col, Row):
            if i >= 0:
                matches[int(i)].append({"sector": int(sec), "camera": int(cam), "ccd": int(ccd),
                                        "x": float(col), "y": float(row), "ffi": intervals})

    footprint = []
    for i, sectors in sorted(matches.items()):
        event = rows[i]
        event["known"] = near_known(event, planets)
        event["coverage"] = sectors
        footprint.append(event)
    (ROOT / "footprint.json").write_text(json.dumps(footprint, indent=2), encoding="utf-8")
    likely_200 = sum(any(s["sector"] >= 56 for s in r["coverage"]) for r in footprint)
    print("matches", len(footprint), "200s", likely_200, flush=True)
    print("confirmed-match", [(x["Name"], x["known"], [s["sector"] for s in x["coverage"]]) for x in footprint if x["known"]], flush=True)

if __name__ == "__main__":
    main()

