"""Open the BnF public transfer folders for the Europeana Newspapers corpus."""

import html
import io
import json
import re
import shutil
import struct
import sys
import time
import zlib
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener


ROOT = 'https://transfert.bnf.fr'
SHARE = ROOT + '/link/e88c3dfd-8bc4-4e1d-aa47-42633ec97615'
PAGE = ROOT + '/webclient/godrive/PublicGoDrive.xhtml'
HERE = Path(__file__).resolve().parent


def folder(name, archive=None, start=None, end=None):
    client = build_opener(HTTPCookieProcessor(CookieJar()))
    initial = client.open(SHARE, timeout=15).read().decode()
    state = html.unescape(re.search(r'name="javax.faces.ViewState"[^>]*value="([^"]+)"', initial)[1])
    target = re.search(r'id="(fileTable:[^"]+)"[^>]*>' + name + r'</a>', initial)[1]
    data = {'javax.faces.partial.ajax': 'true', 'javax.faces.source': target,
            'javax.faces.partial.execute': '@all', 'javax.faces.partial.render': 'breadcrumbForm fileList toolbarForm messages',
            target: target, 'fileList_SUBMIT': '1', 'fileTable_selection': '', 'javax.faces.ViewState': state}
    request = Request(PAGE, urlencode(data).encode(), headers={'Faces-Request': 'partial/ajax', 'Referer': SHARE})
    updated = client.open(request, timeout=15).read().decode()
    (HERE / (name + '-folder.xml')).write_text(updated, encoding='utf-8')
    print(name, len(updated), re.findall(r'<a\b[^>]*>([^<]{3,100})</a>', updated))
    if not archive:
        return
    state = re.search(r'javax.faces.ViewState:\d+">\s*<!\[CDATA\[([^\]]+)', updated)[1]
    target = re.search(r'id="(fileTable:[^"]+)"[^>]*>' + re.escape(archive) + r'</a>', updated)[1]
    data = {target: target, 'fileList_SUBMIT': '1', 'fileTable_selection': '', 'javax.faces.ViewState': state}
    request = Request(PAGE, urlencode(data).encode(), headers={'Referer': SHARE})
    with client.open(request, timeout=45) as response:
        print('Download', archive, response.headers.get('Content-Length'))
        if start is None:
            with (HERE / archive).open('wb') as output:
                shutil.copyfileobj(response, output, 512 * 1024)
            return
        select_issues(io.BufferedReader(response, 256 * 1024), archive, start, end)


def select_issues(stream, archive, start, end):
    prev_year = None
    started = time.monotonic()
    for index in range(200000):
        header = stream.read(30)
        if header[:4] != b'PK\x03\x04':
            print('Reached end of local entries', header[:4]); break
        _, _, flags, method, _, _, _, size, _, name_len, extra_len = struct.unpack('<IHHHHHIIIHH', header)
        name = stream.read(name_len).decode('utf-8')
        stream.read(extra_len)
        date = re.search(r'(?:^|/)(18\d{6})/', name)
        if date and date[1] > end:
            break
        year = date[1][:4] if date else None
        if year and year != prev_year:
            print(archive, name, index, f'{time.monotonic() - started:.1f}s')
            prev_year = year
        keep = date and start <= date[1] <= end and name.endswith('.json')
        if not flags & 8:
            compressed = stream.read(size)
            if keep:
                save_issue(archive, date[1], compressed if method == 0 else zlib.decompress(compressed, -15))
            continue
        if method != 8:
            raise ValueError(f'Unexpected compression method for {name}: {method}')
        decoder = zlib.decompressobj(-15)
        selected = bytearray()
        while not decoder.eof:
            chunk = stream.peek(1)
            if not chunk:
                raise EOFError(name)
            value = decoder.decompress(chunk)
            if keep:
                selected.extend(value)
            stream.read(len(chunk) - len(decoder.unused_data))
        descriptor = stream.read(4)
        stream.read(12 if descriptor == b'PK\x07\x08' else 8)
        if keep:
            save_issue(archive, date[1], selected)


def save_issue(archive, date, payload):
    record = json.loads(payload)
    prefix = f'{archive.removesuffix(".zip")}-{date}'
    (HERE / (prefix + '.json')).write_bytes(payload)
    content = record.get('contentAsText', '')
    if isinstance(content, list):
        content = '\n\n'.join(content)
    (HERE / (prefix + '.txt')).write_text(content, encoding='utf-8')
    print(prefix, record.get('source'), len(content))


if __name__ == '__main__':
    if len(sys.argv) == 4:
        folder('json', *sys.argv[1:])
    elif sys.argv[1:] == ['metadata']:
        SHARE = ROOT + '/link/613f2b17-8640-40b2-aeaa-93c986b5c31e'
        folder('metadonnees', 'EN-OCR-metadonnees.zip')
    else:
        folder('json', 'le_figaro.zip', '18890825', '18890830')
