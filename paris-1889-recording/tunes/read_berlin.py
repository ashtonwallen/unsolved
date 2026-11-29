import re
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

TARGET = 'https://content.staatsbibliothek-berlin.de/zefys/SNP27646518'
HERE = Path(__file__).resolve().parent


def gather(job):
    date, issue, page = job
    code = f'{date}-{issue}-{page}-0-0'
    try:
        with urlopen(f'{TARGET}-{code}.alto.xml',timeout=10) as r:
            root = ET.fromstring(r.read())
        runs = [' '.join(t.get('CONTENT','') for t in b.iter() if t.tag.endswith('}String'))
                for b in root.iter() if b.tag.endswith('}TextBlock')]
        if not runs:
            return None
        output = '\n'.join(runs)
        (HERE / f'berliner-{date}-{issue}-{page}.txt').write_text(output,encoding='utf-8')
        print(code, output[:100],flush=True)
        for hit in re.finditer(r'Ediſon|Edison|Phonograph|Wangemann|Tacianu',output,re.I):
            print(code,output[max(0,hit.start()-160):hit.end()+900],flush=True)
    except (OSError, ET.ParseError):
        return None
    return code


if __name__=='__main__':
    task = [(date,i,p) for date in ('18890914','18890924') for i in range(3) for p in range(1,9)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        fixed = list(pool.map(gather,task))
    print([x for x in fixed if x])
