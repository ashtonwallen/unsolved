import concurrent.futures, pathlib, requests
urls = {
    'll-family': 'https://lloyds-production.s3.eu-west-2.amazonaws.com/_file/general/1908-casualty-returns.pdf',
    'll-archive': 'https://s3.amazonaws.com/lloyds-production/_file/general/1908-casualty-returns.pdf',
    'll-query': 'https://lloyds-production.s3.amazonaws.com/_file/general/1908-casualty-returns.pdf?download=1',
    'register1908': 'https://gloucester-ma.gov/DocumentCenter/View/4715/1908?bidId=',
    'register1908-www': 'https://www.gloucester-ma.gov/DocumentCenter/View/4715/1908',
    'reprint-1909': 'https://books.google.com/books/download/Reprint_of_Hydrographic_Information_from.pdf?id=cMUhAQAAIAAJ&output=pdf',
}
def fetch(item):
    name, url=item
    try:
        response=requests.get(url,timeout=25)
        print(name,response.status_code,len(response.content),response.headers.get('Content-Type'),flush=True)
        if response.content.startswith(b'%PDF'):
            pathlib.Path(name + '.pdf').write_bytes(response.content)
    except requests.RequestException as error:
        print(name, error, flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as workers:
    list(workers.map(fetch,urls.items()))
