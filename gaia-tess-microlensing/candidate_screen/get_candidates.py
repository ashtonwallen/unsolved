
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode
import json
import shutil
import sys
root=Path(__file__).resolve().parent
ranking=json.loads((root/'ranked_s56.json').read_text())
choices=set(sys.argv[1:] or ['Gaia24bnd','Gaia23bvi','Gaia23bsc'])
def check(r):
 name=r['name']
 position=dict(ra=r['ra'],dec=r['dec'])
 segment=r['best_coverage']
 s=segment['sector']
 base='https://mast.stsci.edu/tesscut/api/v0.1/'
 out=root/f'{name}_s{s}_cut15.zip'
 try:
  u=base+'sector?'+urlencode(position)
  resp=json.loads(urlopen(u,timeout=14).read())
  rows=resp['results']
  match=[x for x in rows if int(x['sector'])==s]
  print(name,position,'sector exact:',match,'all:',[(x['sector'],x['camera'],x['ccd']) for x in rows],flush=True)
  if not match or out.exists():
   return
  u=base+'astrocut?'+urlencode(dict(position,sector=s,x=15,y=15,units='px'))
  print(name,'download',u,flush=True)
  with urlopen(Request(u,headers={'User-Agent':'gaia-tess-archive-research/1'}),timeout=90) as resp, out.open('wb') as f:
   shutil.copyfileobj(resp,f)
  print(name,out,out.stat().st_size,flush=True)
 except Exception as e: print(name,type(e).__name__,str(e),flush=True)
with ThreadPoolExecutor(max_workers=3) as pool:
 list(pool.map(check,[r for r in ranking if r['name'] in choices and 'best_coverage' in r]))

