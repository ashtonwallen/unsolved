"""Screen published TESS one-off transit candidates for known moving objects."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from bs4 import BeautifulSoup
import numpy as np
import requests


HERE = Path(__file__).resolve().parent
CANDIDATES = "https://arxiv.org/html/2401.10072v1"
NASA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
RADIUS_DEG = 0.4
CONTROL_EPOCH = {"225.01": 2458355.119}


def get_targets():
    response = requests.get(CANDIDATES, timeout=30)
    response.raise_for_status()
    page = BeautifulSoup(response.text, "html.parser")
    table = page.find("table", id="S3.T2.2")
    if table is None:
        raise RuntimeError("Could not find Magliano et al. Table 2")
    identifiers = []
    for row in table.select("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all(("th", "td"), recursive=False)]
        identifiers.extend(cells[index] for index in (0, 3, 6) if len(cells) == 9 and cells[index + 1] == "PC")
    if len(identifiers) != 38:
        raise RuntimeError(f"Unexpected Magliano et al. candidate count: {len(identifiers)}")
    identifiers += ["225.01", "2456.01"]
    values = ",".join(f"'{value}'" for value in identifiers)
    fields = "toi,tid,ra,dec,pl_tranmid,pl_trandurh,pl_trandep,st_tmag,tfopwg_disp"
    query = f"SELECT {fields} FROM toi WHERE toi IN ({values})"
    response = requests.get(NASA_TAP, params={"query": query, "format": "json"}, timeout=30)
    response.raise_for_status()
    targets = []
    for row in response.json():
        center = SkyCoord(row["ra"], row["dec"], unit="deg", frame="icrs")
        beta = center.barycentrictrueecliptic.lat.deg
        role = "control" if row["toi"] in ("225.01", "2456.01") else "candidate"
        if role == "candidate" and (abs(beta) > 25 or row["tfopwg_disp"] not in ("PC", "APC")):
            continue
        row["epoch_bjd_tdb"] = CONTROL_EPOCH.get(row["toi"], row["pl_tranmid"])
        row["role"] = role
        row["ecliptic_lat_deg"] = float(beta)
        targets.append(row)
    return sorted(targets, key=lambda row: (row["role"], abs(row["ecliptic_lat_deg"])))


def query_skybot(target, epoch, cache):
    radius = RADIUS_DEG
    cache_dir = cache / str(target["toi"])
    cache_dir.mkdir(exist_ok=True, parents=True)
    cached = cache_dir / f"{epoch:.7f}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    parameters = {
        "-ep": f"{epoch:.8f}",
        "-ra": str(target["ra"]),
        "-dec": str(target["dec"]),
        "-rd": str(radius),
        "-observer": "@tess",
        "-mime": "json",
        "-output": "all",
        "-filter": "0",
        "-objFilter": "101",
        "-from": "research",
    }
    failures = []
    for attempt in range(3):
        if attempt == 1:
            parameters["-output"] = "basic"
        if attempt == 2:
            parameters.update({"-rd": "0.41", "-output": "all", "-observer": "@-95"})
        try:
            reply = requests.get(SKYBOT, params=parameters, timeout=(8, 28))
            if reply.status_code == 204:
                result = {"epoch_utc_jd": epoch, "request": reply.url, "objects": [], "status": 204}
                cached.write_text(json.dumps(result, indent=2), encoding="utf-8")
                return result
            data = reply.json()
            if reply.ok and isinstance(data, list):
                result = {"epoch_utc_jd": epoch, "request": reply.url, "objects": data}
                cached.write_text(json.dumps(result, indent=2), encoding="utf-8")
                return result
            if reply.ok and isinstance(data, dict) and data.get("flag") == 0:
                result = {"epoch_utc_jd": epoch, "request": reply.url, "objects": [], "message": data}
                cached.write_text(json.dumps(result, indent=2), encoding="utf-8")
                return result
            failures.append((reply.status_code, str(data)[:220]))
        except (requests.RequestException, ValueError) as error:
            failures.append(str(error)[:220])
        time.sleep(attempt + 1)
    return {"epoch_utc_jd": epoch, "errors": failures}


def point_geometry(origin, record):
    coord = SkyCoord(record["RA (hms)"], record["DEC (dms)"], unit=(u.hourangle, u.deg))
    east, north = origin.spherical_offsets_to(coord)
    return np.array([east.arcsec, north.arcsec])


def closest_approach(samples, start, stop):
    best = None
    for time_jd, position, _ in samples:
        if start <= time_jd <= stop:
            distance = np.linalg.norm(position)
            if best is None or distance < best[0]:
                best = distance, time_jd
    for (t1, x1, _), (t2, x2, _) in zip(samples, samples[1:]):
        if t1 >= stop or t2 <= start:
            continue
        displacement = x2 - x1
        square = displacement @ displacement
        fraction = 0.0 if square == 0 else (-x1 @ displacement) / square
        fraction = np.clip(fraction, max(0, (start - t1) / (t2 - t1)), min(1, (stop - t1) / (t2 - t1)))
        distance = np.linalg.norm(x1 + fraction * displacement)
        if best is None or distance < best[0]:
            best = distance, t1 + fraction * (t2 - t1)
    return best


def screen(target, cache):
    # The catalog epoch is barycentric. Before opening a FITS file, widen the estimated
    # topocentric event interval by 12 minutes to absorb plausible light-travel corrections.
    mid = Time(target["epoch_bjd_tdb"], format="jd", scale="tdb").utc.jd
    half_hours = 0.5 * float(target["pl_trandurh"] or 4)
    span = (half_hours + 2) / 24
    epochs = np.linspace(mid - span, mid + span, 9)
    results = [query_skybot(target, float(epoch), cache) for epoch in epochs]
    origin = SkyCoord(target["ra"], target["dec"], unit="deg")
    tracks = {}
    for result in results:
        for record in result.get("objects", []):
            name = str(record.get("Num") or record["Name"])
            geometry = point_geometry(origin, record)
            tracks.setdefault(name, []).append((result["epoch_utc_jd"], geometry, record))
    hit_list = []
    for key, samples in tracks.items():
        closest = closest_approach(
            samples, mid - (half_hours + 0.2) / 24, mid + (half_hours + 0.2) / 24
        )
        if closest is None:
            continue
        distance, when = closest
        _, _, row = min(samples, key=lambda sample: abs(sample[0] - when))
        magnitude = row.get("VMag (mag)")
        magnitude = None if magnitude is None else float(magnitude)
        vm_flux_ppm = None
        if target["st_tmag"] is not None and magnitude is not None:
            vm_flux_ppm = 1e6 * 10 ** (-0.4 * (magnitude - target["st_tmag"]))
        hit_list.append({
            "toi": target["toi"],
            "event_key": target.get("event_key", target["toi"]),
            "identifier": key,
            "object_name": row["Name"],
            "distance_arcsec": round(float(distance), 3),
            "closest_epoch_utc_jd": round(float(when), 8),
            "closest_offset_hours": round(24 * (when - mid), 3),
            "skybot_sample_count": len(samples),
            "skybot_vmag": magnitude,
            "skybot_error_arcsec": row.get("Err (arcsec)"),
            "v_to_t_flux_ppm": None if vm_flux_ppm is None else round(vm_flux_ppm, 2),
            "catalog_depth_ppm": target["pl_trandep"],
        })
    hit_list.sort(key=lambda row: row["distance_arcsec"])
    failures = [result for result in results if "errors" in result]
    metadata = {
        "toi": target["toi"],
        "event_key": target.get("event_key", target["toi"]),
        "role": target["role"],
        "catalog_midpoint_bjd_tdb": target["epoch_bjd_tdb"],
        "duration_h": target["pl_trandurh"],
        "query_count": len(results),
        "query_failures": failures,
        "object_count": len(hit_list),
        "within_150_arcsec": sum(row["distance_arcsec"] <= 150 for row in hit_list),
        "nearest": hit_list[:5],
    }
    print(json.dumps(metadata), flush=True)
    return metadata, hit_list


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", help="Limit checks to an event key or TOI number")
    parser.add_argument("--targets-file", type=Path, default=HERE / "targets.json")
    args = parser.parse_args()
    targets_path = args.targets_file
    if targets_path.exists():
        targets = json.loads(targets_path.read_text(encoding="utf-8"))
    else:
        targets = get_targets()
        targets_path.write_text(json.dumps(targets, indent=2), encoding="utf-8")
    if args.target:
        targets = [
            target for target in targets
            if target["toi"] in args.target or target.get("event_key") in args.target
        ]
    if not targets:
        raise RuntimeError("No matching targets")
    with ThreadPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(lambda row: screen(row, HERE / "skybot"), targets))
    metadata, tracks = zip(*results)
    suffix = "-selected" if args.target else ""
    (HERE / f"screen-summary{suffix}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = [row for target in tracks for row in target]
    if rows:
        with (HERE / f"screen-objects{suffix}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
