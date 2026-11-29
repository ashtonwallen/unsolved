import re
from pathlib import Path
import pymupdf
def inspect(name, indexes):
    path = Path(name+'.pdf')
    if not path.exists():
        return
    with pymupdf.open(path) as d:
        print(name,len(d),flush=True)
        for i in indexes:
            try:
                page=d[i]
            except IndexError:
                continue
            text=page.get_text(sort=True)
            print(i+1,repr(text[:130]), flush=True)
            for line in text.splitlines():
                if re.search(r"modoc|multnomah|cape ann|91519|92110|spear|loss of american",line,re.I):
                    print(repr(line),flush=True)
            if name == 'merchant1909' and 397 <= i <= 406:
                page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(f'register1909-p{i+1}.png')
inspect('merchant1909',range(397,407))
with pymupdf.open('eveningchronicle.pdf') as d:
    page=d[3]
    bounds=page.search_for("Machias schooner Modoc sank")
    print(bounds)
    if bounds:
        a=bounds[0]
        clip=pymupdf.Rect(a.x0-9,a.y0-5,a.x1+90,a.y1+163) & page.rect
        page.get_pixmap(matrix=pymupdf.Matrix(3,3),clip=clip).save("evening-chronicle-article.png")
