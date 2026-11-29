import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
SIA = "https://irsa.ipac.caltech.edu/SIA"
HSA = "https://archives.esac.esa.int/hsa/whsa-tap-server/tap/sync"
ISO = "https://nida.esac.esa.int/nida-sl-tap/tap/sync"
HIPS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"


def tap(query):
    return dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query)


def fetch(job):
    name, service, params, suffix = job
    url = service + "?" + urlencode(params)
    request = Request(url, headers={"User-Agent": "Astronomical archive coverage check/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            data = response.read()
        (ROOT / (name + suffix)).write_bytes(data)
        (ROOT / (name + ".url")).write_text(url, encoding="ascii")
        if suffix == ".csv":
            rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig").strip())))
            return name, sum(any(row.values()) for row in rows), data[:300] if rows else b""
        return name, len(data), data[:100]
    except Exception as exc:
        content = exc.read()[:1100] if hasattr(exc, "read") else b""
        return name, str(exc), content


def main():
    center = "35.3 -49.25 1.5"
    geom = "CIRCLE('ICRS',35.3,-49.25,1.5)"
    query_control = [
        ("spitzer_control", SIA, {"COLLECTION": "spitzer_sha", "INSTRUMENT": "MIPS", "POS": "CIRCLE 53.125 -27.8 0.05", "RESPONSEFORMAT": "CSV", "MAXREC": 4}, ".csv"),
        ("herschel_control", HSA, tap("SELECT TOP 4 observation_id, start_time, ra, dec FROM hsa.v_active_observation WHERE 1=INTERSECTS(CIRCLE('ICRS',53.125,-27.8,0.05),polygon_fov)"), ".csv"),
        ("iso_control", ISO, tap("SELECT TOP 4 tdt, utc_start, ra_deg, dec, aotname FROM ida.observations WHERE 1=INTERSECTS(CIRCLE('ICRS',10.68470833,41.26875,0.083333),s_region_fov)"), ".csv"),
    ]
    jobs = query_control + [
        ("spitzer_mips", SIA, {"COLLECTION": "spitzer_sha", "INSTRUMENT": "MIPS", "POS": "CIRCLE " + center, "RESPONSEFORMAT": "CSV"}, ".csv"),
        ("spitzer_far_ir", SIA, {"COLLECTION": "spitzer_sha", "BAND": "0.000045 0.00020", "POS": "CIRCLE " + center, "RESPONSEFORMAT": "CSV"}, ".csv"),
        ("far_ir_any_irsa", SIA, {"BAND": "0.000045 0.00021", "POS": "CIRCLE " + center, "RESPONSEFORMAT": "CSV", "MAXREC": 1000}, ".csv"),
        ("sofia_any", SIA, {"FACILITY": "SOFIA", "POS": "CIRCLE " + center, "RESPONSEFORMAT": "CSV"}, ".csv"),
        ("sofia_control", SIA, {"FACILITY": "SOFIA", "POS": "CIRCLE 83.82 -5.39 0.1", "RESPONSEFORMAT": "CSV", "MAXREC": 4}, ".csv"),
        ("herschel_geometry", HSA, tap("SELECT observation_id,start_time,end_time,ra,dec,instrument_oid,observing_mode_oid,target_name,polygon_fov FROM hsa.v_active_observation WHERE 1=INTERSECTS(" + geom + ",polygon_fov)"), ".csv"),
        ("herschel_pointings", HSA, tap("SELECT observation_id,start_time,end_time,ra,dec,instrument_oid,observing_mode_oid,target_name,polygon_fov FROM hsa.v_active_observation WHERE 1=CONTAINS(POINT('ICRS',ra,dec)," + geom + ")"), ".csv"),
        ("iso_geometry", ISO, tap("SELECT tdt,utc_start,utc_end,ra_deg,dec,aotname,target,wavelengths,s_region_fov FROM ida.observations WHERE 1=INTERSECTS(" + geom + ",s_region_fov)"), ".csv"),
        ("isophot_cutout", HIPS, {"hips": "CDS/P/ISOPHOT/170", "width": 500, "height": 500, "fov": 2, "projection": "TAN", "coordsys": "icrs", "ra": 35.3, "dec": -49.25, "format": "fits"}, ".fits"),
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(fetch, jobs):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
