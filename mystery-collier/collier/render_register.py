import pymupdf
from pathlib import Path
for year,pp,triggers in ((1908,102,('91519','99.8')), (1911,0,('Multnomah','92110','Stranded'))):
    text=Path(f'merchant{year}.txt').read_text(encoding='utf-8')
    for i,t in enumerate(text.split('\f')):
        if all(term in t for term in triggers):
            if year==1908 and 'Mish' not in t:
                continue
            print(year,i+1,repr(t[:120]),flush=True)
            with pymupdf.open(f'merchant{year}.pdf') as d:
                d[i].get_pixmap(matrix=pymupdf.Matrix(1.6,1.6)).save(f'merchant{year}-key{i+1}.png')
