from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
def fetch(i):
    item=f'shipregistersenr{i:02d}unse'
    u=f'https://archive.org/metadata/{item}'
    try:
        resp=requests.get(u,timeout=14)
        j=resp.json()
        print(item,resp.status_code,j.get('metadata',{}).get('title'),j.get('metadata',{}).get('volume'),flush=True)
        choices=[x['name'] for x in j.get('files',[]) if x['name'].endswith('_djvu.txt')]
        if choices:
            r=requests.get(f'https://archive.org/download/{item}/{choices[0]}',timeout=20)
            print(choices[0],r.status_code,len(r.content),flush=True)
            if r.ok:
                name=Path('machias'+str(i)+'.txt')
                name.write_bytes(r.content)
    except Exception as e:
        print(e,flush=True)
with ThreadPoolExecutor() as p:
    list(p.map(fetch,[1,2]))
