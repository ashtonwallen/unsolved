"""Fetch the NAC line range covering the padded soft-landing union ellipse using the CORRECTED geometry
(softlib.rawgeo handles -X frames). usage: soft_fetch2.py plan|fetch ID ... -> data/nac_soft/{ID}_ell2.npy"""
import json, sys, re, os, numpy as np, urllib.request
from matplotlib.path import Path
from softlib import rawgeo
IDX={d['id']:d for d in json.load(open('../data/nac_index.json'))}
BASE='https://pds.mcp.nasa.gov/data/store/img/lunar_reconnaissance_orbiter/pds4/lroc/lro-l-lroc-3-cdr/'
OUT='../data/nac_soft'; KM=1737.4*np.pi/180
def ellipse(lat0,lon0,a=6.5,b=5.0,az=64.4,n=180):
    t=np.linspace(0,2*np.pi,n); th=np.radians(az)
    x=a*np.cos(t)*np.cos(th)-b*np.sin(t)*np.sin(th); y=a*np.cos(t)*np.sin(th)+b*np.sin(t)*np.cos(th)
    return Path(np.c_[lat0+y/KM, lon0+x/KM])
E1,E2=ellipse(0.414,358.352),ellipse(0.43,358.38)
def label(d):
    fn=f'{OUT}/{d["id"]}.xml'
    if not os.path.exists(fn): urllib.request.urlretrieve(BASE+d['path'].split('/',1)[1].replace('.IMG','.xml'),fn)
    x=open(fn,encoding='utf8').read(); a=x[x.index('<Array_2D_Image>'):]
    off=int(re.search(r'<offset unit="byte">(\d+)',a).group(1)); el=[int(v) for v in re.findall(r'<elements>(\d+)',a)[:2]]
    return off,el[0],el[1],float(re.search(r'<scaling_factor>([^<]+)',a).group(1))
for fid in sys.argv[2:]:
    d=IDX[fid]; off,nl,ns,sc=label(d); nu=d['naz']>180
    m=dict(line0=0,nl=nl,ns=ns,northup=nu)
    gy,gx=np.mgrid[0:nl:50,0:ns:50]; la,lo=rawgeo(d,m,gy,gx); pts=np.c_[la.ravel(),lo.ravel()]
    ins=(E1.contains_points(pts)|E2.contains_points(pts)).reshape(gy.shape)
    rows=np.where(ins.any(1))[0]
    if len(rows)==0: print(fid,'no overlap'); continue
    a=max(0,int(gy[rows[0],0])-400); b=min(nl,int(gy[rows[-1],0])+450)
    print(fid,d['flight'],f'lines {a}-{b} of {nl}',f'{(b-a)*ns*2/1e6:.0f} MB',f'ellipse fraction of grid pts {ins.mean():.3f}',flush=True)
    if sys.argv[1]!='fetch': continue
    fn=f'{OUT}/{fid}_ell2.npy'
    if os.path.exists(fn): continue
    req=urllib.request.Request(BASE+d['path'].split('/',1)[1],headers={'Range':f'bytes={off+a*ns*2}-{off+b*ns*2-1}'})
    arr=np.frombuffer(urllib.request.urlopen(req,timeout=900).read(),'<i2').reshape(b-a,ns); np.save(fn,arr)
    json.dump(dict(id=fid,line0=a,line1=b,nl=nl,ns=ns,scale=sc,northup=bool(nu),res=d['res'],inc=d['inc'],morning=d['morning']),open(fn.replace('.npy','.json'),'w'))
