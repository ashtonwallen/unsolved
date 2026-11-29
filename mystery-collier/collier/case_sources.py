from pathlib import Path
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import requests

urls = {
    "expedition": "https://www.marine-ed.org/news/the-case-of-the-mystery-schooner-at-stellwagen",
    "ncei": "https://www.ncei.noaa.gov/archive/atrac/projectdetails.html?id=16630",
    "usgs": "https://cmgds.marine.usgs.gov/catalog/whcmsc/data_series/DS-99/mb_bathy10m.arcg.html",
}
def get(item):
    key,url=item
    if Path(key+".html").exists():
        return
    try:
        resp=requests.get(url,timeout=12)
        print(key,resp.status_code,len(resp.content),flush=True)
        if resp.ok:
            Path(key+".html").write_bytes(resp.content)
    except requests.RequestException as exc:
        print(exc,flush=True)
with ThreadPoolExecutor() as p:
    list(p.map(get,urls.items()))
r = requests.get('https://archive.org/advancedsearch.php',
                 params={'q': 'title:"Ship registers and enrollments of Machias"',
                         'fl[]': ['identifier','volume','title'], 'rows':20,'output':'json'},timeout=12)
print('Machias catalog',r.status_code,r.json().get('response'),flush=True)
