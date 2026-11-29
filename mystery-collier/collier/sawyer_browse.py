from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from html.parser import HTMLParser
import requests
import re

BASE = 'https://sawyer.advantage-preservation.com/'
class Results(HTMLParser):
    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if d.get('id') in ('hdnbindresultSERPcontent','hdnbindresultSERPdatastr','hdnQUrl'):
            print(d.get('id'), d.get('value','')[:320], flush=True)

def retrieve(task):
    name, year, month=task
    try:
        with requests.Session() as s:
            s.get(BASE,timeout=12)
            response=s.post(BASE+'search',data={'BrowseYear':year,'BrowseMonth':month,'BrowseMonthIndex':str(12 if month=='December' else 1),
                 'BrowseCurrentPageNumber':'1','BrowsePublicationID':'0','solrtype':'7'},headers={'Referer':BASE},timeout=20)
        print(name,response.status_code,response.url,len(response.content),flush=True)
        Path(name+'.html').write_bytes(response.content)
        Results().feed(response.text)
    except requests.RequestException as exc:
        print(name,exc,flush=True)

with ThreadPoolExecutor(max_workers=2) as p:
    list(p.map(retrieve, [('sawyer-dec1908','1908','December'),('sawyer-jan1909','1909','January')]))
