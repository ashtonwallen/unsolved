import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
urls={
  'kennebec':'https://www.loc.gov/resource/sn82014248/1908-12-31/ed-1/?sp=1&st=text',
  'tribune':'https://www.loc.gov/resource/sn83030214/1908-12-31/ed-1/?sp=1&st=text',
  'noaa-weather':'https://library.noaa.gov/weather-climate/daily-weather-maps',
  'localdec':'https://sawyer.advantage-preservation.com/search?by=1908&bm=December',
  'lloyds-mirror':'https://f.openpdfs.org/qlgyMXamgMG.pdf',
}
def get(item):
    k,u=item
    try:
        r=requests.get(u,timeout=15)
        print(k,r.status_code,len(r.content),r.url,flush=True)
        if r.ok and k!='lloyds-mirror':
            Path(k+'.html').write_bytes(r.content)
    except requests.RequestException as exc:
        print(k,exc,flush=True)
with ThreadPoolExecutor() as p:
    list(p.map(get,urls.items()))
