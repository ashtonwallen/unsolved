from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent


def search(label,title):
    query = f'(bib.title adj "{title}") and (bib.doctype any "c") and (bib.publicationdate <= "1889")'
    endpoint = 'https://catalogue.bnf.fr/api/SRU?'
    url = endpoint + urlencode(dict(version='1.2',operation='searchRetrieve',query=query,
                                    recordSchema='unimarcXchange',maximumRecords=100))
    with urlopen(url,timeout=20) as response:
        data = response.read()
    (HERE / f'bnf-{label}.xml').write_bytes(data)
    root = ET.fromstring(data)
    count = [el.text for el in root if el.tag.endswith('numberOfRecords')]
    messages = [el.text for el in root.iter() if el.tag.endswith('message')]
    results = []
    for el in root.iter():
        if not el.tag.endswith('}record') or 'type' not in el.attrib:
            continue
        fields = {}
        for f in el:
            if f.tag.endswith('}datafield'):
                tag = f.attrib['tag']
                fields.setdefault(tag,[]).append(' '.join(s.text or '' for s in f))
            if f.tag.endswith('}controlfield') and f.attrib['tag']=='003':
                fields.setdefault('003',[]).append(f.text)
        results.append(' | '.join(' '.join(fields.get(k,[])) for k in ('200','210','700','701','856','003')))
    return url,count,messages,results


if __name__=='__main__':
    labels = [('chanson','chanson russe'),('chant','chant russe'),('melodie','melodie russe')]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for url,count,messages,results in pool.map(lambda x:search(*x),labels):
            print(url, count,messages)
            print('\n'.join(results))
