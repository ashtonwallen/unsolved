"""Fetch public catalog snapshots for scan_footprint.py."""
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
PLANET_QUERY = (
    "select pl_name,hostname,ra,dec,disc_year,discoverymethod,pl_refname "
    "from ps where discoverymethod='Microlensing' and default_flag=1"
)
SOURCES = {
    "gaia": "https://gsaweb.ast.cam.ac.uk/alerts/alerts.csv",
    "times": "https://tess.mit.edu/public/files/TESS_FFI_observation_times.csv",
    "known": "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
             + urlencode({"query": PLANET_QUERY, "format": "csv"}),
}
HEADERS = {"gaia": b"#Name", "times": b"Sector,Orbit", "known": b"pl_name,"}

def main():
    for name, url in SOURCES.items():
        path = ROOT / name
        if path.exists():
            data = path.read_bytes()
        else:
            request = Request(url, headers={"User-Agent": "gaia-tess-archive-research/1"})
            with urlopen(request, timeout=60) as stream:
                data = stream.read()
            if not data.startswith(HEADERS[name]):
                raise ValueError(f"Unexpected response from {url}")
            path.write_bytes(data)
        print(name, len(data), sha256(data).hexdigest(), url, flush=True)

if __name__ == "__main__":
    main()

