from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
urls = {'HomePageScript.js':'https://sawyer.advantage-preservation.com/Scripts/HomePageScript.js','SearchQueryBuilderScript.js':'https://sawyer.advantage-preservation.com/Scripts/SearchQueryBuilderScript.js'}
def get(item):
    key, url=item
    r=requests.get(url,timeout=18)
    print(key,r.status_code,len(r.content),flush=True)
    if r.ok:
        Path(key).write_bytes(r.content)
with ThreadPoolExecutor() as pool:
    list(pool.map(get,urls.items()))
