import urllib.request, json, re, concurrent.futures, pathlib
base='https://api.onb.ac.at/iiif/presentation/v3/manifest/ANNO_'
days=['188910'+str(i) for i in range(28,32)]+['188911'+str(i).zfill(2) for i in list(range(1,13))+[15,25,26,27]]
papers=['apr','nfp','wrz','nwg','waz']
ids=[p+d for d in days for p in papers]
def by_issue(i):
 try:
  data=json.load(urllib.request.urlopen(base+i,timeout=8))
  search=data['service'][-1]['id']
  response=json.load(urllib.request.urlopen(search+'?q=Ronacher',timeout=8))
  pages={int(h['target'].split('/canvas/')[1].split('#')[0]) for h in response.get('items',[])}
  return (i,[(p,data['items'][p-1]['seeAlso'][-1]['id']) for p in pages])
 except Exception as e: return i,[]
def get(task):
 i,p,u=task
 try:
  c=urllib.request.urlopen(u,timeout=9).read().decode('utf-8')
  pattern=r't\s*a\s*[ck]\s*[ij]?\s*a\s*n[ou]?|t\s*a\s*c\s*i\s*n'
  hits=[x for x in c.splitlines() if re.search(pattern,x,re.I) and ('quart' in x.lower() or re.search(r't\s*a\s*c\s*i\s*a\s*n',x,re.I))]
  if hits and any('ach' in x.lower() for x in c.splitlines()):
   pathlib.Path(f'ronacher-{i}-{p}.txt').write_text(c,encoding='utf-8')
   return i,p,hits
 except Exception: pass
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
 tasks=[]
 for i, matches in ex.map(by_issue,ids):
  if matches:
   print(i,len(matches),flush=True)
   tasks.extend((i,p,u) for p,u in matches)
 for result in ex.map(get,tasks):
  if result: print('MATCH',result,flush=True)
