"""Fetch only the NAC line ranges that cover the soft-landing union ellipse (or a small box around Surveyor 6).
usage: soft_fetch.py plan|fetch ID[:s6] ..."""
import json, sys, re, os, numpy as np, urllib.request
from matplotlib.path import Path
exec(open('scripts/soft_cover.py').read().split("idx=json.load")[0])
IDX={d['id']:d for d in json.load(open('data/nac_index.json'))}
BASE='https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/'
OUT='data/nac_soft'
def poly(d):
    c=np.array(d['corners']); cc=c.mean(0); ang=np.arctan2(c[:,0]-cc[0],c[:,1]-cc[1]); return Path(c[np.argsort(ang)]),c
def label(d):
    fn=f'{OUT}/{d["id"]}.xml'
    if not os.path.exists(fn): urllib.request.urlretrieve(BASE+d['path'].split('/',1)[1].replace('.IMG','.xml'),fn)
    x=open(fn,encoding='utf8').read(); a=x[x.index('<Array_2D_Image>'):]
    off=int(re.search(r'<offset unit="byte">(\d+)',a).group(1)); el=[int(v) for v in re.findall(r'<elements>(\d+)',a)[:2]]
    sc=float(re.search(r'<scaling_factor>([^<]+)',a).group(1))
    return off,el[0],el[1],sc
def lrange(d,s6=False,margin=800):
    p,c=poly(d); latmax,latmin=c[:,0].max(),c[:,0].min()
    if s6: lo,hi=S6[0]-0.012,S6[0]+0.012
    else:
        q=P[p.contains_points(P)]; lo,hi=q[:,0].min()-0.004,q[:,0].max()+0.004
    off,nl,ns,sc=label(d)
    northup=d['naz']>180
    f=lambda lat:((latmax-lat) if northup else (lat-latmin))/(latmax-latmin)*nl
    a,b=sorted([f(lo),f(hi)]); a=max(0,int(a)-margin); b=min(nl,int(b)+margin)
    return a,b,off,nl,ns,sc,northup
mode=sys.argv[1]
for arg in sys.argv[2:]:
    fid,_,tag=arg.partition(':'); d=IDX[fid]; s6=tag=='s6'
    a,b,off,nl,ns,sc,nu=lrange(d,s6, margin=1500 if s6 else 800)
    mb=(b-a)*ns*2/1e6
    print(fid,tag or 'ell',f'lines {a}-{b} of {nl}',f'{mb:.0f} MB','northup',nu,flush=True)
    if mode!='fetch': continue
    fn=f'{OUT}/{fid}_{tag or "ell"}.npy'
    if os.path.exists(fn): continue
    req=urllib.request.Request(BASE+d['path'].split('/',1)[1],headers={'Range':f'bytes={off+a*ns*2}-{off+b*ns*2-1}'})
    buf=urllib.request.urlopen(req,timeout=600).read()
    arr=np.frombuffer(buf,'<i2').reshape(b-a,ns)
    np.save(fn,arr)
    json.dump(dict(id=fid,line0=a,line1=b,nl=nl,ns=ns,scale=sc,northup=bool(nu),res=d['res'],inc=d['inc'],morning=d['morning']),open(fn.replace('.npy','.json'),'w'))
