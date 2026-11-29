from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from pymupdf import open as pdf_open

ANNUAL = 'https://www.ibiblio.org/hyperwar/AMH/USMM/Annual_List/'
BASIS = {'merchant1908': ANNUAL+'1908.pdf', 'merchant1909': ANNUAL+'1909.pdf',
         'merchant1910': ANNUAL+'1910.pdf', 'merchant1911': ANNUAL+'1911.pdf',
         'life1909': 'https://upload.wikimedia.org/wikipedia/commons/9/99/Annual_report_of_the_United_States_Life-Saving_Service_for_the_fiscal_year_ended_June_30%2C_1909_%28IA_annualreportofun00unit_2%29.pdf'}
def fetch(item):
    name,url = item
    path=Path(name+'.pdf')
    if not path.exists():
        r=requests.get(url,timeout=65)
        print(name,r.status_code,len(r.content),flush=True)
        if not r.content.startswith(b'%PDF'):
            return
        path.write_bytes(r.content)
    with pdf_open(path) as p:
        pages=[page.get_text(sort=True) for page in p]
    Path(name+'.txt').write_text("\f".join(pages),encoding='utf-8')
    for i,s in enumerate(pages):
        lines=s.splitlines()
        for j,line in enumerate(lines):
            if any(term.lower() in line.lower() for term in ('Modoc','91519','92110','Multnomah','Myra W. Spear')):
                print(name, 'PDF p.',i+1,repr(line.strip()),flush=True)
with ThreadPoolExecutor(max_workers=5) as pool:
    for future in [pool.submit(fetch,item) for item in BASIS.items()]:
        try:
            future.result()
        except Exception as error:
            print(error,flush=True)
