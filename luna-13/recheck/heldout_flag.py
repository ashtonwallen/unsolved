"""Download independent LROC observations and make a comparison of the top flag."""

import csv
import json
import math

from hardware_screen import align_to, load, montage, rowcol, solar_angles, HERE, WORK
from orbital_tiles import frame_for, METERS_PER_LAT


TRAINING = (
    "M114362299LC", "M1262888907LC", "M1424973003LC",
    "M1471857800RC", "M1522172705LC",
)
INDEPENDENT = (
    "M1494083888LC", "M1428466286LC", "M1474199931LC",
    "M1127533482RC", "M193368258LC",
)


def main():
    with (HERE / "luna13-core-joint.csv").open(newline="") as flags:
        first = next(csv.DictReader(flags))
    lat, lon = float(first["latitude_n"]), float(first["longitude_e"])
    dy = 530 / METERS_PER_LAT
    dx = dy / math.cos(math.radians(lat))
    region = (lon - dx, lat - dy, lon + dx, lat + dy)
    source = json.loads((WORK / "qm-survey.json").read_text())["features"]
    metadata = {f["properties"]["product_id"]: f for f in source}
    frames = [
        load(frame_for(metadata[name], region, 15, 512, 5))
        for name in (*TRAINING, *INDEPENDENT)
    ]
    reference = frames[0]
    y, x = rowcol(reference, (lat, lon))
    registered = {}
    registration_anchors = {}
    for frame in frames[1:]:
        anchors = [reference]
        if frame.name in INDEPENDENT:
            target_az, target_elevation = solar_angles(frame)

            def lighting_distance(anchor):
                az, elevation = solar_angles(anchor)
                return abs(math.remainder(az - target_az, 2 * math.pi)) + abs(elevation - target_elevation)

            anchors.extend(sorted(registered.values(), key=lighting_distance))
        for anchor in anchors:
            aligned = align_to(anchor, frame)
            if aligned is not None and aligned.valid[y, x]:
                registered[frame.name] = aligned
                registration_anchors[frame.name] = anchor.name
                break
    result = {
        "flag": first,
        "reference": reference.name,
        "training_registered": [name for name in TRAINING if name in registered],
        "independent_registered": [name for name in INDEPENDENT if name in registered],
        "registration_anchors": registration_anchors,
    }
    (HERE / "heldout-flag.json").write_text(json.dumps(result, indent=2) + "\n")
    montage(
        "heldout-flag-training", [reference, *[registered[n] for n in TRAINING if n in registered]],
        [(y, x, "Flag in screen images")],
    )
    montage(
        "heldout-flag-independent", [reference, *[registered[n] for n in INDEPENDENT if n in registered]],
        [(y, x, "Flag in independent images\nFirst column is reference")],
    )


if __name__ == "__main__":
    main()
