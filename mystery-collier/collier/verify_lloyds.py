from pathlib import Path
from pymupdf import open as pdf_open, Matrix
import requests
p=Path("lloyds1908.pdf")
if not p.exists():
    r=requests.get('https://f.openpdfs.org/qlgyMXamgMG.pdf',timeout=20)
    print(r.status_code,len(r.content),flush=True)
    if r.content.startswith(b'%PDF'):
        p.write_bytes(r.content)
if p.exists():
    with pdf_open(p) as d:
        for page in d:
            search=page.search_for('Modoc')
            if search:
                print('Page',page.number+1,'rect=',search)
                page.get_pixmap(matrix=Matrix(2,2)).save('lloyds-modoc.png')
                text=page.get_text(sort=True)
                for row in text.splitlines():
                    if 'Modoc' in row or 'Cape Ann' in row:
                        print(row.strip()[:350])
