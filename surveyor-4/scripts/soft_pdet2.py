"""Corrected coverage / P(detect) for the intact-lander search after the -X line-direction fix.
Scanned pixels = those whose OLD (unflipped) geometry fell in the padded union ellipse; their TRUE ground position
uses the corrected rawgeo. Coverage = fraction of the 3-sigma ellipse whose 0.002-deg cells contain scanned pixels."""
import json, numpy as np
from matplotlib.path import Path
from softlib import *
RULE={'M131657295RC':'10_5','M132841231LC':'0_2','M132841231RC':'0_2'}
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
KM=1737.4*np.pi/180
def ellipse(lat0,lon0,a,b,az=64.4,n=180):
    t=np.linspace(0,2*np.pi,n); th=np.radians(az)
    x=a*np.cos(t)*np.cos(th)-b*np.sin(t)*np.sin(th); y=a*np.cos(t)*np.sin(th)+b*np.sin(t)*np.cos(th)
    return Path(np.c_[lat0+y/KM, lon0+x/KM])
E1,E2=ellipse(0.414,358.352,6.5,5.0),ellipse(0.43,358.38,6.5,5.0)
G=0.002
def cells(la,lo): return set(zip(np.floor(la/G).astype(int).tolist(),np.floor(lo/G).astype(int).tolist()))
frames=[]
for fid,rule in RULE.items():
    o=json.load(open(f'../out/soft/{fid}_measure.json')); e=json.load(open(f'../out/soft/{fid}_ell.json'))
    m=json.load(open(f'../data/nac_soft/{fid}_ell.json')); d=idx[fid]; dold=dict(d); dold['flight']='+X'
    gy,gx=np.mgrid[0:m['line1']-m['line0']:20,0:m['ns']:20]
    la0,lo0=rawgeo(dold,m,gy,gx); pts=np.c_[la0.ravel(),lo0.ravel()]
    ins=E1.contains_points(pts)|E2.contains_points(pts)
    la1,lo1=rawgeo(d,m,gy,gx); la1,lo1=la1.ravel()[ins],lo1.ravel()[ins]
    ufrac=o.get('usable_area',e['area_km2'])/e['area_km2']; r=o['table'][rule]['recovery']*ufrac
    frames.append((fid,cells(la1,lo1),r))
    print(f'{fid} ({d["flight"]}): scanned pixels truly at lat {la1.min():.3f}-{la1.max():.3f} (thought {la0.ravel()[ins].min():.3f}-{la0.ravel()[ins].max():.3f}); effective recovery {r:.2f}')
g=np.mgrid[0.0:0.8:G, 358.1:358.7:G].reshape(2,-1).T+G/2
for name,(la0,lo0) in {'tied':(0.414,358.352),'raw':(0.43,358.38)}.items():
    P=g[ellipse(la0,lo0,6.0,4.5).contains_points(g)]
    th=np.radians(64.4); dy=(P[:,0]-la0)*KM; dx=(P[:,1]-lo0)*KM
    u=dx*np.cos(th)+dy*np.sin(th); v=-dx*np.sin(th)+dy*np.cos(th); w=np.exp(-0.5*((u/2.0)**2+(v/1.5)**2))
    miss=np.ones(len(P)); cov=np.zeros(len(P))
    key=list(zip(np.floor(P[:,0]/G).astype(int).tolist(),np.floor(P[:,1]/G).astype(int).tolist()))
    for fid,cs,r in frames:
        ins=np.array([k in cs for k in key]); miss[ins]*=(1-r); cov+=ins
    pd=1-miss
    print(f"{name} ellipse: covered {np.mean(cov>0):.2f} (prob-weighted {(w*(cov>0)).sum()/w.sum():.2f}); P(detect) uniform {pd.mean():.2f}, prob-weighted {(pd*w).sum()/w.sum():.2f}")
