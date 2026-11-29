"""Fetch NAC CDR lines covering a latitude band (by index corners) into data/nac_soft/{ID}_{TAG}.npy.
usage: strip_fetch.py ID LATLO LATHI TAG"""
import json, sys, re, os, numpy as np, urllib.request
IDX={d['id']:d for d in json.load(open('../data/nac_index.json'))}
BASE='https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/'
OUT='../data/nac_soft'
def label(d):
    fn=f'{OUT}/{d["id"]}.xml'
    if not os.path.exists(fn): urllib.request.urlretrieve(BASE+d['path'].split('/',1)[1].replace('.IMG','.xml'),fn)
    x=open(fn,encoding='utf8').read(); a=x[x.index('<Array_2D_Image>'):]
    off=int(re.search(r'<offset unit="byte">(\d+)',a).group(1)); el=[int(v) for v in re.findall(r'<elements>(\d+)',a)[:2]]
    return off,el[0],el[1],float(re.search(r'<scaling_factor>([^<]+)',a).group(1))
fid,lo,hi,tag=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; d=IDX[fid]
c=np.array(d['corners']); latmax,latmin=c[:,0].max(),c[:,0].min(); off,nl,ns,sc=label(d); nu=d['naz']>180
f=lambda lat:((latmax-lat) if nu else (lat-latmin))/(latmax-latmin)*nl
a,b=sorted([f(lo),f(hi)]); a=max(0,int(a)); b=min(nl,int(b))
fn=f'{OUT}/{fid}_{tag}.npy'
print(fid,tag,f'lines {a}-{b} of {nl}',f'{(b-a)*ns*2/1e6:.0f} MB',flush=True)
if not os.path.exists(fn):
    req=urllib.request.Request(BASE+d['path'].split('/',1)[1],headers={'Range':f'bytes={off+a*ns*2}-{off+b*ns*2-1}'})
    arr=np.frombuffer(urllib.request.urlopen(req,timeout=900).read(),'<i2').reshape(b-a,ns); np.save(fn,arr)
    json.dump(dict(id=fid,line0=a,line1=b,nl=nl,ns=ns,scale=sc,northup=bool(nu),res=d['res'],inc=d['inc'],morning=d['morning']),open(fn.replace('.npy','.json'),'w'))
