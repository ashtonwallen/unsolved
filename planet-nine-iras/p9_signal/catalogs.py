from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
NOIRLAB = "https://datalab.noirlab.edu/tap/sync"
SIMBAD = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
VIZIER = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
SITES = {"iras": (35.74075, -48.5125), "akari": (35.18379, -49.2135)}


def cone(ra, dec, radius):
    return (f"1=CONTAINS(POINT('ICRS',ra,dec),"
            f"CIRCLE('ICRS',{ra},{dec},{radius}))")


def fetch(job):
    name, endpoint, sql = job
    params = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": sql}
    url = f"{endpoint}?{urlencode(params)}"
    try:
        with urlopen(url, timeout=35) as response:
            body = response.read().decode("utf-8", errors="replace")
        (HERE / f"{name}.csv").write_text(body, encoding="utf-8")
        print(name, len(body.splitlines()) - 1, body[:350].replace("\n", " | "), flush=True)
    except Exception as error:
        print(name, error, flush=True)


jobs = [
    ("irsa_schemas", TAP, "SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE '%iras%' OR table_name LIKE '%akari%'"),
    ("vizier_schemas", VIZIER, "SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE 'II/298/%' OR table_name LIKE 'II/275/%'"),
]
for name, (ra, dec) in SITES.items():
    jobs.extend([
        (f"{name}_wise", TAP, f"SELECT designation,ra,dec,w1mpro,w2mpro,w3mpro,w4mpro,w3snr,w4snr,cc_flags,ext_flg FROM allwise_p3as_psd WHERE {cone(ra, dec, 0.04)}"),
        (f"{name}_ls", NOIRLAB, f"SELECT ra,dec,type,flux_g,flux_r,flux_i,flux_z,flux_w1,flux_w2,flux_w3,flux_w4 FROM ls_dr10.tractor WHERE {cone(ra, dec, 0.02)}"),
        (f"{name}_simbad", SIMBAD, f"SELECT main_id,otype,ra,dec FROM basic WHERE {cone(ra, dec, 0.12)}"),
    ])

with ThreadPoolExecutor(max_workers=8) as executor:
    list(executor.map(fetch, jobs))
