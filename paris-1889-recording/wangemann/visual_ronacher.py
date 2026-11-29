"""Locate entertainment display ads in original ÖNB newspaper scans."""
import argparse
import concurrent.futures
import io
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ONLINE = 'https://api.onb.ac.at/iiif/presentation/v3/manifest/ANNO_'
OUTPUT = HERE / 'ronacher-visual'


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent':'Research manuscript check'})
    with urllib.request.urlopen(request, timeout=15) as response:
        return response.read()


def get_issue(issue_id):
    cache = OUTPUT / f'{issue_id}.json'
    try:
        if cache.exists():
            return json.loads(cache.read_text(encoding='utf-8'))
        payload = fetch(ONLINE+issue_id)
        data = json.loads(payload)
    except (OSError, ValueError):
        return None
    cache.write_bytes(payload)
    return data


def get_url(canvas):
    return canvas['items'][0]['items'][0]['body']['service'][0]['id']


def get_thumb(task):
    issue_id, idx, canvas = task
    cache = OUTPUT / f'{issue_id}-{idx:02}.jpg'
    if cache.exists():
        return cache
    try:
        pic = Image.open(io.BytesIO(fetch(get_url(canvas)+'/full/215,/0/default.jpg')))
        pic.convert('RGB').save(cache,quality=83)
        return cache
    except OSError:
        return None


def capture_montage(issue_id, issue, pages):
    columns, cell_w, cell_h = 6, 218, 352
    rows = (len(pages)+columns-1)//columns
    sheet = Image.new('RGB',(columns*cell_w,rows*cell_h),'white')
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(pages):
        x, y = (i%columns)*cell_w,(i//columns)*cell_h
        draw.text((x+3,y+4),f'{i+1:02d}',fill='black')
        if path:
            with Image.open(path) as pic:
                sheet.paste(pic,(x,y+21))
    sheet.save(OUTPUT/f'{issue_id}-sheet.jpg',quality=89)
    print(issue_id,issue['label']['none'][0],len(pages),sum(x is not None for x in pages),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('issue',nargs='+')
    parser.add_argument('--page',type=int)
    parser.add_argument('--size',type=int,default=1200)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for issue_id, issue in zip(args.issue,ex.map(get_issue,args.issue)):
            if issue is None:
                print(issue_id, 'missing',flush=True)
                continue
            if args.page:
                canvas = issue['items'][args.page-1]
                url = get_url(canvas)+f'/full/{args.size},/0/default.jpg'
                payload=fetch(url)
                out=OUTPUT/f'{issue_id}-{args.page:02}-{args.size}.jpg'
                out.write_bytes(payload)
                print(out,url,canvas['id'],flush=True)
            else:
                pages = list(ex.map(get_thumb,[(issue_id,i,canvas)
                           for i,canvas in enumerate(issue['items'],1)]))
                capture_montage(issue_id,issue,pages)


if __name__ == '__main__':
    main()

