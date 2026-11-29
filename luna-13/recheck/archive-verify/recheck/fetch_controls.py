"""Retrieve LROC cutouts of published Apollo hardware and Surveyor 5."""

import json
import math
from pathlib import Path
import sys

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))

from orbital_tiles import frame_for, METERS_PER_LAT


CONTROLS = {
    "a11": ((23.47315, .67322), [
        "M175124932RC", "M129133239RC", "M170409762LC", "M177481212RC",
        "M1277607697LC", "M1157600009RC",
    ]),
    "a12": ((-23.4249, -3.0098), [
        "M175428601RC", "M144775952LC", "M109386083RC", "M1524276844RC",
        "M1469248775RC", "M1525444335LC", "M1512576175LC", "M177785917RC",
    ]),
    "s5": ((23.1942, 1.4551), [
        "M1422057289LC", "M1376299219RC", "M1276430230LC", "M1511100689LC",
        "M102007306RC", "M1218808909RC",
    ]),
}


def main():
    for name, ((lon, lat), ids) in CONTROLS.items():
        metadata = json.loads((WORK/"recheck"/f"{name}-footprints.json").read_text())["features"]
        by_id = {f["properties"]["product_id"]:f for f in metadata}
        dy = 580 / METERS_PER_LAT
        dx = dy / math.cos(math.radians(lat))
        paths = []
        for product in ids:
            result = frame_for(by_id[product],(lon-dx,lat-dy,lon+dx,lat+dy),15,512,5)
            paths.append(result.name)
        (WORK/"recheck"/f"{name}-cutouts.json").write_text(json.dumps(paths,indent=2))


if __name__=="__main__":
    main()
