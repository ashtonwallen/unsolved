from pymupdf import open as pdf_open, Matrix
with pdf_open('merchant1909.pdf') as doc:
    page=doc[396]
    print(page.get_text(sort=True))
    page.get_pixmap(matrix=Matrix(1.75,1.75)).save("merchant1909-loss389.png")
