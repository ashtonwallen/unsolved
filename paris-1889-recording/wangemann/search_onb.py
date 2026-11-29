import urllib.request, json, re, datetime, concurrent.futures, pathlib, urllib.error
base='https://api.onb.ac.at/iiif/presentation/v3/manifest/'
days=['18891029','18891030']+['1889110'+str(i) for i in range(2,9)]
papers=['apr','nfp','wrz','fdb','nwg','nwt','pld','pwr','waz']
ids=[p+d for d in days for p in papers]
def manifest(i):
 try:
  d=json.load(urllib.request.urlopen(base+'ANNO_'+i,timeout=10))
  return i,[(c['label']['none'][0],c['seeAlso'][-1]['id']) for c in d['items'] if c.get('seeAlso')]
 except Exception as e: return i, []
def get(task):
 i,p,u=task
 try:
  response=urllib.request.urlopen(u,timeout=12).read().decode('utf-8')
  pattern=r'wang[eai]mann|tac[ij]an|statiano|damenquartett|(?:phonogra|fonogra)|fremden\s+presse|ausw[aä]rtigen\s+presse'
  if re.search(pattern,response,re.I):
   t=response.splitlines()
   hits=[(k,x) for k,x in enumerate(t) if re.search(pattern,x,re.I)]
   pathlib.Path(f'onb-{i}-{p}.txt').write_text(response,encoding='utf-8')
   return i,p,hits
 except Exception as e:
  if int(p)==1: print('ERR',i,p,e)
 return None
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
 tasks=[]
 for i, pages in pool.map(manifest,ids):
  if pages:
   print('ISSUE',i,len(pages),flush=True)
   tasks.extend((i,page,url) for page,url in pages)
 for result in pool.map(get,tasks):
  if result: print('MATCH',str(result),flush=True)
