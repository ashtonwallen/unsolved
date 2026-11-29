"""Rebuild the Magliano et al. single-transit audit inputs from public archives."""

import csv
import io
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

import requests


PAPER = "https://arxiv.org/html/2401.10072v1#S3.SS2"
TOI_ARCHIVE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
ORBIT_TIMES = "https://tess.mit.edu/public/files/TESS_orbit_times.csv"
FFI_TIMES = "https://tess.mit.edu/public/files/TESS_FFI_observation_times.csv"
TESSCUT_SECTOR = "https://mast.stsci.edu/tesscut/api/v0.1/sector"
TESSCUT_PIXELS = "https://mast.stsci.edu/tesscut/api/v0.1/astrocut"
MAST_MANIFEST = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_tp.sh"
MAST_DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file/"
EXOFOP_TARGET = "https://exofop.ipac.caltech.edu/tess/target.php"
QLP_ARCHIVE = "https://archive.stsci.edu/hlsps/qlp"
CONTROLS = {"225.01": 1355.119, "2456.01": None}
RESTORE_DISCOVERY_EPOCH = {"5564.01"}
JD_UNIX_EPOCH = 2440587.5


class TableReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.table = self.row = self.cell = None

    def handle_starttag(self, tag, attributes):
        if tag == "table" and self.table is None:
            self.table = []
        if tag == "tr" and self.table is not None:
            self.row = []
        if tag in ("td", "th") and self.row is not None:
            self.cell = []

    def handle_data(self, value):
        if self.cell is not None:
            self.cell.append(value)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join(" ".join(self.cell).split()))
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.table.append(self.row)
            self.row = None
        if tag == "table" and self.table is not None and self.row is None:
            self.tables.append(self.table)
            self.table = None


def get(url, params=None):
    response = requests.get(url, params=params, timeout=(10, 90))
    response.raise_for_status()
    return response


def read_paper_table():
    reader = TableReader()
    reader.feed(get(PAPER).text)
    table = next(table for table in reader.tables if table[0][:4] == ["TOI", "Disposition", "Comments", "TOI"])
    signals = {}
    for row in table[1:]:
        for pos in range(0, len(row), 3):
            name, disposition, remarks = row[pos:pos+3]
            if re.fullmatch(r"\d+\.\d{2}", name):
                signals[name] = (disposition, remarks)
    return signals


def query_toi(ids):
    columns = (
        "toi,tid,ra,dec,tfopwg_disp,pl_tranmid,pl_tranmiderr1,pl_tranmiderr2,"
        "pl_trandurh,pl_trandep,pl_orbper,pl_orbperlim,st_tmag,toi_created,rowupdate"
    )
    values = ",".join(repr(value) for value in ids)
    query = f"select {columns} from toi where toi in ({values})"
    return get(TOI_ARCHIVE, {"query": query, "format": "json"}).json()


def ecliptic_latitude(ra, dec):
    ra, dec = map(math.radians, (ra, dec))
    obliquity = math.radians(23.4392911)
    sine_beta = math.sin(dec) * math.cos(obliquity) - math.cos(dec) * math.sin(obliquity) * math.sin(ra)
    return math.degrees(math.asin(sine_beta))


def query_coverage(row):
    result = get(TESSCUT_SECTOR, {"ra": row["ra"], "dec": row["dec"]}).json()
    return row["toi"], {int(item["sector"]): item for item in result["results"]}


def julian_day(iso_time):
    dt = datetime.fromisoformat(iso_time).replace(tzinfo=timezone.utc)
    return dt.timestamp() / 86400 + JD_UNIX_EPOCH


def read_intervals(text, start_col, end_col):
    rows = csv.DictReader(line for line in io.StringIO(text) if not line.startswith("#"))
    return [
        (int(row["Sector"]), row["Orbit"], julian_day(row[start_col]), julian_day(row[end_col]))
        for row in rows if row[start_col] and row[end_col]
    ]


def match_interval(coverage, intervals, approximate_jd_utc):
    matches = [
        (sector, orbit) for sector, orbit, start, end in intervals
        if sector in coverage and start <= approximate_jd_utc <= end
    ]
    return matches[0] if len(matches) == 1 else (None, None)


def get_manifest(sector):
    return sector, get(MAST_MANIFEST.format(sector=sector)).text


def qlp_product_url(sector, tic):
    number = f"{tic:016d}"
    subdirs = "/".join(number[index:index+4] for index in range(0, 16, 4))
    sector_name = f"s{sector:04d}"
    product = f"hlsp_qlp_tess_ffi_{sector_name}-{number}_tess_v01_llc.fits"
    return f"{QLP_ARCHIVE}/{sector_name}/{subdirs}/{product}"


def fits_range_status(url):
    if url is None:
        return None
    with requests.get(url, headers={"Range": "bytes=0-1023"}, stream=True, timeout=(10, 20)) as response:
        return response.status_code if response.ok and response.raw.read(6) == b"SIMPLE" else None


def verify_products(row):
    row["spoc_tpf_fits_http"] = fits_range_status(row["spoc_tpf_url"])
    row["qlp_lc_fits_http"] = fits_range_status(row["qlp_lc_url"])


def read_exofop(row):
    text = get(EXOFOP_TARGET, {"id": row["tid"]}).text
    candidate_name = f"TOI {row['toi']}"
    candidates = []
    histories = []
    for label, target in (("rowData", candidates), ("rowData3", histories)):
        match = re.search(rf"\bvar {label}\s*=\s*(?=\[)", text)
        if match is None:
            continue
        records, _ = json.JSONDecoder().raw_decode(text[match.end():])
        target.extend(record for record in records if record.get("toi") == candidate_name)
    summary = next(iter(candidates), {})
    history = [{key: record.get(key) for key in ("epoch", "epoch_e", "per", "dep_p", "dur", "pdate")}
               for record in histories if isinstance(record.get("epoch"), (float, int))]
    return row["toi"], {
        "source_url": f"{EXOFOP_TARGET}?id={row['tid']}",
        "detection_pipeline": summary.get("source"),
        "sectors_in_vetting_record": summary.get("sector"),
        "vetting_notes": summary.get("notes"),
        "event_parameter_records": history,
    }


def write_csv(path, data):
    if not data:
        return
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    output = Path(__file__).resolve().parent
    paper_rows = read_paper_table()
    ids = list(CONTROLS) + [name for name, item in paper_rows.items() if item[0] == "PC"]
    rows = query_toi(ids)
    write_json(output / "nasa_toi_snapshot.json", rows)
    selected = []
    for row in rows:
        epoch = row["pl_tranmid"]
        if epoch is None:
            continue
        name = row["toi"]
        beta = ecliptic_latitude(row["ra"], row["dec"])
        if name not in CONTROLS and (row["tfopwg_disp"] != "PC" or abs(beta) > 25):
            continue
        paper_epoch = CONTROLS.get(name)
        selected.append({
            **row,
            "ecliptic_lat_deg": beta,
            "paper_status": paper_rows[name][0],
            "paper_notes": paper_rows[name][1],
            "control": name in CONTROLS,
            "event_epoch_source": "Magliano §3.4" if paper_epoch is not None else "Current NASA TOI archive",
            "bjd_tdb": 2457000 + paper_epoch if paper_epoch is not None else epoch,
            "btjd": paper_epoch if paper_epoch is not None else epoch - 2457000,
            "event_depth_ppm": row["pl_trandep"],
            "event_duration_hours": row["pl_trandurh"],
        })
    selected.sort(key=lambda row: (row["control"], abs(row["ecliptic_lat_deg"])))
    write_csv(output / "candidates_initial.csv", selected)
    by_sector = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        orbit_file = pool.submit(get, ORBIT_TIMES)
        ffi_file = pool.submit(get, FFI_TIMES)
        coverage = dict(pool.map(query_coverage, selected))
        orbit_intervals = read_intervals(orbit_file.result().text, "Start of Orbit", "End of Orbit")
        ffi_intervals = read_intervals(ffi_file.result().text, "Start Time", "End Time")
        exofop_history = dict(pool.map(read_exofop, selected))
        write_json(output / "exofop_history.json", exofop_history)
        for row in selected:
            exofop = exofop_history[row["toi"]]
            if row["toi"] in RESTORE_DISCOVERY_EPOCH:
                # The current catalogue epoch is later than this TOI's original alert.
                original = min(exofop["event_parameter_records"], key=lambda record: record["epoch"])
                row["bjd_tdb"] = original["epoch"]
                row["btjd"] = original["epoch"] - 2457000
                row["event_epoch_source"] = "Earlier ExoFOP Planet Parameters record"
                row["event_depth_ppm"] = original["dep_p"]
                # The earlier record has no duration. Use the updated fit as a scan window only.
                row["event_duration_hours"] = original.get("dur") or row["pl_trandurh"]
            # TDB and target barycentric corrections differ from UTC by minutes.
            # This epoch is for selecting a sector only. Use original FITS times for the event fit.
            jd = row["bjd_tdb"]
            utc = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=jd-JD_UNIX_EPOCH)
            sectors = coverage[row["toi"]]
            sector, orbit = match_interval(sectors, orbit_intervals, jd)
            ffi_sector, _ = match_interval(sectors, ffi_intervals, jd)
            pointing = sectors.get(sector, {})
            row.update({
                "approx_clock_bjd_not_utc": utc.isoformat(timespec="seconds"),
                "sector": sector,
                "orbit": orbit,
                "camera": pointing.get("camera"),
                "ccd": pointing.get("ccd"),
                "exofop_detection_pipeline": exofop["detection_pipeline"],
                "exofop_sectors": exofop["sectors_in_vetting_record"],
                "ffi_interval_covers_approx_epoch": ffi_sector == sector and sector is not None,
                "tesscut_sectors": ",".join(map(str, sorted(sectors))),
                "tesscut_pixels_url": requests.Request("GET", TESSCUT_PIXELS, params={
                    "ra": row["ra"], "dec": row["dec"], "x": 19, "y": 19, "sector": sector,
                }).prepare().url if sector is not None else None,
            })
            if sector is not None:
                by_sector.setdefault(sector, []).append(row)
            print(row["toi"], row["tid"], f"BTJD={row['btjd']:.5f}", f"sector={sector}", flush=True)
        write_csv(output / "candidates_sectors.csv", selected)
        manifests = dict(pool.map(get_manifest, sorted(by_sector)))
    for row in selected:
        sector = row["sector"]
        manifest = manifests.get(sector, "")
        source = re.search(rf"tess\d+-s{sector:04d}-{row['tid']:016d}-\d+-s_tp\.fits", manifest) if sector is not None else None
        product = source.group() if source is not None else None
        row["spoc_2min_tpf"] = product
        row["spoc_tpf_url"] = f"{MAST_DOWNLOAD}?uri=mast:TESS/product/{product}" if product else None
        row["spoc_lc_url"] = row["spoc_tpf_url"].replace("_tp.fits", "_lc.fits") if product else None
        row["qlp_lc_url"] = qlp_product_url(sector, row["tid"]) if sector is not None else None
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify_products, selected))
    write_csv(output / "candidates_verified.csv", selected)
    write_json(output / "candidates_verified.json", selected)
    print(f"{len(selected)-len(CONTROLS)} retained candidates, {len(CONTROLS)} published moving-object controls", flush=True)


if __name__ == "__main__":
    main()
