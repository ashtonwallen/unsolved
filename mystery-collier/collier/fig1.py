from pymupdf import open as pdf_open, Matrix
with pdf_open('ecology2022.pdf') as d:
    for page in d:
        t=page.get_text()
        if 'Fig. 1.' in t or 'Figure 1.' in t:
            print(page.number+1, [l for l in t.splitlines() if 'Figure 1.' in l or 'Fig. 1.' in l])
            page.get_pixmap(matrix=Matrix(2,2)).save(f'ecology-p{page.number+1}.png')
