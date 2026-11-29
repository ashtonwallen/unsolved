
from PIL import Image,ImageDraw,ImageFont,ImageOps
from pathlib import Path

ROOT = Path(__file__).parent
PANELS = (
    ("Cyrus dedication","LC-DIG-ppmsca-32077","cyrus",(188,159,721,831)),
    ("Zouave portrait","LC-DIG-ppmsca-27235","zouave",(165,178,699,835)),
    ("Boy with campaign badge","LC-DIG-ppmsca-36463","boy",(599,80,928,481)),
)
def main():
    width, height = 408, 553
    sheet=Image.new("RGB",(3*width,height),"#ffffff")
    draw=ImageDraw.Draw(sheet)
    title_font=ImageFont.load_default(size=23)
    subtitle=ImageFont.load_default(size=16)
    for i,(title,ident,file,rectangle) in enumerate(PANELS):
        image=Image.open(ROOT/"sources"/(file+".jpg")).crop(rectangle).convert("L")
        image=ImageOps.autocontrast(image,cutoff=.5).convert("RGB")
        image.thumbnail((width-24,height-73))
        left=i*width+(width-image.width)//2
        sheet.paste(image,(left,12))
        draw.text((i*width+15,height-49),title,fill="#111111",font=title_font)
        draw.text((i*width+15,height-19),ident,fill="#444444",font=subtitle)
    sheet.save(ROOT/"known-backdrop.png")

if __name__ == "__main__":
    main()

