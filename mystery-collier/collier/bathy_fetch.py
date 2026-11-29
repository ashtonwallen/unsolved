from pathlib import Path
import requests
p = Path('mb_bathy10m.zip')
u = 'https://pubs.usgs.gov/ds/99/massbay_gis/2_multibeam/grids/mb_bathy10m.zip'
if not p.exists():
    with requests.get(u, timeout=45,stream=True) as r:
        print(r.status_code, r.headers.get('Content-Length'),flush=True)
        r.raise_for_status()
        part=p.with_suffix('.part')
        with part.open('wb') as f:
            for chunk in r.iter_content(1<<20):
                f.write(chunk)
                if f.tell()>220_000_000:
                    raise RuntimeError('File exceeds transfer budget')
        part.replace(p)
import zipfile
with zipfile.ZipFile(p) as z:
    print(z.namelist()[:45])
