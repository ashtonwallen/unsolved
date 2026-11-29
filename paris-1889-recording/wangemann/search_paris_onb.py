import urllib.request, json, re, concurrent.futures, pathlib
base='https://api.onb.ac.at/iiif/presentation/v3/manifest/ANNO_'
days=['188908'+str(i) for i in range(25,32)]
papers=['apr','nfp','nwg','wrz','fdb','waz','nwt']
ids=[p+d for d in days for p in papers]
def manifest(i):
 try:
  d=json.load(urllib.request.urlopen(base+i,timeout=8))
  return i,[(c['label']['none'][0],c['seeAlso'][-1]['id']) for c in d['items'] if c.get('seeAlso')]
 except Exception: return i,[]
def get(task):
 i,p,u=task
 try:
  content=urllib.request.urlopen(u,timeout=10).read().decode('utf-8')
  pattern=r't\s*a\s*c\s*i\s*a\s*n|mounet|coquelin|granier|\bpaulus\b|figaro|wang[eai]mann'
  if re.search(pattern,content,re.I):
   t=content.splitlines()
   hits=[(k,x) for k,x in enumerate(t) if re.search(pattern,x,re.I)]
   pathlib.Path(f'paris-onb-{i}-{p}.txt').write_text(content,encoding='utf-8')
   return i,p,hits
 except Exception: pass
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 tasks=[]
 for i,pages in pool.map(manifest,ids):
  if pages:
   print('ISSUE',i,len(pages),flush=True)
   tasks.extend((i,p,u) for p,u in pages)
 for result in pool.map(get,tasks):
  if result: print('MATCH',result,flush=True)
