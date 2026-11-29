from pymupdf import open as pdf_open, Matrix
with pdf_open('eveningchronicle.pdf') as d:
    d[3].get_pixmap(matrix=Matrix(.95,.95)).save("evening-full.png")
with pdf_open('merchant1910.pdf') as d:
    for i,p in enumerate(d):
        if 300<i and 'Marcus Edwards' in p.get_text(sort=True) and '118.0' in p.get_text():
            print(i+1,p.get_text(sort=True)[:90])
            p.get_pixmap(matrix=Matrix(1.6,1.6)).save("merchant1910-marcus.png")
