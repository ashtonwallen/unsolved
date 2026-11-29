"""P(detect) for the corrected-geometry intact-lander search (ell2 strips).
Scanned pixels = ell2 strip pixels whose corrected geo is inside the padded union ellipse (as in soft_scan).
usage: soft_pdet3.py 'FID:rule' ...   rule = '{hq}_{fa}' key in the measure table"""
import sys, json, numpy as np
from matplotlib.path import Path
from softlib import *
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
KM=1737.4*np.pi/180; G=0.002
def ellipse(lat0,lon0,a,b,az=64.4,n=180):
    t=np.linspace(0,2*np.pi,n); th=np.radians(az)
    x=a*np.cos(t)*np.cos(th)-b*np.sin(t)*np.sin(th); y=a*np.cos(t)*np.sin(th)+b*np.sin(t)*np.cos(th)
    return Path(np.c_[lat0+y/KM, lon0+x/KM])
E1,E2=ellipse(0.414,358.352,6.5,5.0),ellipse(0.43,358.38,6.5,5.0)
frames=[]
for arg in sys.argv[1:]:
    fid,rule=arg.split(':'); o=json.load(open(f'../out/soft/{fid}_ell2_measure.json')); e=json.load(open(f'../out/soft/{fid}_ell2.json'))
    m=json.load(open(f'../data/nac_soft/{fid}_ell2.json')); d=idx[fid]
    gy,gx=np.mgrid[0:m['line1']-m['line0']:20,40:m['ns']-60:20]; la,lo=rawgeo(d,m,gy,gx); la,lo=la.ravel(),lo.ravel()
    ins=E1.contains_points(np.c_[la,lo])|E2.contains_points(np.c_[la,lo])
    cs=set(zip(np.floor(la[ins]/G).astype(int).tolist(),np.floor(lo[ins]/G).astype(int).tolist()))
    uf=o['usable_area']/e['area_km2']; t=o['table'][rule]; r=t['recovery']*uf
    frames.append((fid,cs,r)); print(f"{fid}: scanned {e['area_km2']:.1f} km2, usable {uf:.2f}, rule {rule} recovery {t['recovery']:.2f} -> effective {r:.2f}, shortlist {t['n']}")
g=np.mgrid[0.0:0.8:G,358.1:358.7:G].reshape(2,-1).T+G/2
for name,(la0,lo0) in {'tied':(0.414,358.352),'raw':(0.43,358.38)}.items():
    P=g[ellipse(la0,lo0,6.0,4.5).contains_points(g)]; th=np.radians(64.4); dy=(P[:,0]-la0)*KM; dx=(P[:,1]-lo0)*KM
    u=dx*np.cos(th)+dy*np.sin(th); v=-dx*np.sin(th)+dy*np.cos(th); w=np.exp(-0.5*((u/2.0)**2+(v/1.5)**2))
    key=list(zip(np.floor(P[:,0]/G).astype(int).tolist(),np.floor(P[:,1]/G).astype(int).tolist()))
    miss=np.ones(len(P)); cov=np.zeros(len(P))
    for fid,cs,r in frames:
        ins=np.array([k in cs for k in key]); miss[ins]*=(1-r); cov+=ins
    pd=1-miss
    print(f"{name}: covered {np.mean(cov>0):.2f} (prob-weighted {(w*(cov>0)).sum()/w.sum():.2f}); P(detect) uniform {pd.mean():.2f}, prob-weighted {(pd*w).sum()/w.sum():.2f}")
