from pathlib import Path
import concurrent.futures,requests
urls = {'sawyer': 'https://sawyer.advantage-preservation.com/', 'sawyerq':'https://sawyer.advantage-preservation.com/search?k=modoc&t=39093&i=t&d=12/29/1908-01/15/1909', 'll': 'https://lloyds-production.s3.amazonaws.com/_file/general/1908-casualty-returns.pdf', 'ldsmachias':'https://ldsgenealogy.com/ME/books/Ship-registers-and-enrollments-of-Machias-Maine-1780-1930.htm'}
def fetch(item):
    name,url=item
    try:
        r=requests.get(url,timeout=15)
        print(name,r.status_code,len(r.content),r.url,flush=True)
        if name=='ll':
            print(r.text[:350],flush=True)
        else:
            Path(name+'.html').write_bytes(r.content)
    except Exception as error:
        print(error,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(fetch,urls.items()))
