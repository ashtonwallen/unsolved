"""Render issue thumbnails to locate display ads missing from the OCR."""
from pathlib import Path
import sys
import pymupdf
from PIL import Image, ImageDraw


def montage(path):
    with pymupdf.open(path) as issue:
        columns = 7
        cell_w, cell_h = 205, 282
        rows = (len(issue) + columns - 1) // columns
        sheet = Image.new('RGB', (columns*cell_w, rows*cell_h), 'white')
        text = ImageDraw.Draw(sheet)
        for i, page in enumerate(issue):
            x, y = (i % columns)*cell_w, (i // columns)*cell_h
            scale = 200 / page.rect.width
            bitmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
            pic = Image.frombytes('RGB', (bitmap.width, bitmap.height), bitmap.samples)
            sheet.paste(pic, (x, y+18))
            text.text((x+7, y+2), str(i+1), fill='black')
        sheet.save(path.with_name(path.stem+'-montage.jpg'))


if __name__ == '__main__':
    for filename in sys.argv[1:]:
        montage(Path(filename))

