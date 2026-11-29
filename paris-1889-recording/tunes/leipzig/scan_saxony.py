"""Check openly published Leipzig newspaper OCR for the quartet."""

import concurrent.futures
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
NS = {'a': 'http://www.loc.gov/standards/alto/ns-v2#'}
BASE = 'https://digital.slub-dresden.de/data/kitodo'
TITLES = {'leipzig': 'LeipTaunA_453042023', 'dresden': 'DresNa_501434038'}
SURNAME = re.compile(r'\b(?:[fjs5]?t|st|l)[aoöuü][cgçsz][sz]?i?[aoe]n[uoiae]?\b|'
                     r'\b[ts][aou][csz][ice][aion][nuo]?[ouiae]?\b|'
                     r'Geschwister.{0,14}(?:Ta|St|To)|ungarische.{0,30}Quartett', re.I)
VENUE = re.compile(r'Kr[yi]stall[\s–-]*Palast|Alberthalle|Michaelis[mn]esse', re.I)


def get_page(args):
    city, month, day, page = args
    issue = f'{TITLES[city]}-1889{month:02}{day:02}'
    url = f'{BASE}/{issue}/{issue}_ocr/{page:08}.xml'
    cache = HERE/f'{issue}-{page:02}.txt'
    if cache.exists():
        full_text = cache.read_text(encoding='utf-8')
    else:
        try:
            with urllib.request.urlopen(url, timeout=13) as response:
                root = ET.fromstring(response.read())
        except urllib.error.HTTPError as error:
            return str(error.code), []
        except (OSError, ET.ParseError):
            return 'error', []
        blocks = []
        for block in root.findall('.//a:TextBlock',NS):
            lines = []
            for line in block.findall('a:TextLine',NS):
                words = [word.attrib['CONTENT'] for word in line.findall('a:String',NS)]
                lines.append(' '.join(words))
            blocks.append(' '.join(lines).replace('- ', ''))
        full_text = '\n'.join(blocks)
        cache.write_text(full_text, encoding='utf-8')
    hits = []
    for line in full_text.splitlines():
        hit = SURNAME.search(line)
        venue = VENUE.search(line)
        if hit:
            excerpt = line[max(0,hit.start()-100):hit.end()+220]
            hits.append((issue,page,'NAME',excerpt))
        if venue:
            excerpt = line[max(0,venue.start()-42):venue.end()+450]
            hits.append((issue,page,'VENUE',excerpt))
    return 'ok', hits


def main():
    city, month, first, last, pages = sys.argv[1:]
    work = [(city,int(month),day,p) for day in range(int(first),int(last)+1)
            for p in range(1,int(pages)+1)]
    tally = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for status, hits in pool.map(get_page,work):
            tally[status] = tally.get(status,0) + 1
            for row in hits:
                print(*row, sep=' | ',flush=True)
    print(tally,flush=True)


if __name__ == '__main__':
    main()

