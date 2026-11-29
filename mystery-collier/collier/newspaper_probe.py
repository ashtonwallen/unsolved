from concurrent.futures import ThreadPoolExecutor
import json,re
from pathlib import Path
from urllib.parse import urljoin
import requests
archive='https://sawyer.advantage-preservation.com/'
def search(task):
    name,term,from_date,to_date=task
    form={'Searchsetjsonstring': json.dumps({'SearchMoreSet':[{'searchType':'1','searchQuery':term,'joinType':'2'}]}),
          'AdvanceSearch.DateFrom':from_date,'AdvanceSearch.DateTo':to_date,
          'LeftNavSearchMode':'between','BrowsePublicationID':'0','BrowseMonthIndex':'0','solrtype':'7'}
    try:
        with requests.Session() as s:
            r=s.get(archive,timeout=12)
            response=s.post(urljoin(archive,'search'),data=form,headers={'Referer':archive},timeout=22)
        print(name,response.status_code,response.url,len(response.content),flush=True)
        Path(name+'.html').write_bytes(response.content)
    except requests.RequestException as exc:
        print(name,exc,flush=True)
def mirror():
    url='https://pdfroom.com/books/lloyds-register-casualty-returns-1908/qlgyMXamgMG'
    try:
        r=requests.get(url,timeout=15)
        print('pdfroom',r.status_code,len(r.content),flush=True)
        Path('pdfroom.html').write_bytes(r.content)
        for line in r.text.splitlines():
            if re.search(r'iframe|\.pdf|/api/|fileUrl',line,re.I):
                print(line.strip()[:210],flush=True)
    except requests.RequestException as exc:
        print(exc,flush=True)
with ThreadPoolExecutor(max_workers=3) as pool:
    for f in [pool.submit(mirror),pool.submit(search,('sawyer-modoc','Modoc','12/27/1908','01/10/1909')),pool.submit(search,('sawyer-rob-roy','Rob Roy','12/27/1908','01/10/1909'))]:
        f.result()
