"""Combined probability that an intact S6-like Surveyor in the soft-landing ellipse would have been found.
Per reviewed frame: recovery under its review rule x usable-area fraction. Unreviewed frames count as 0."""
import json, numpy as np
from matplotlib.path import Path
from softlib import *
RULE={'M131657295RC':'10_5','M132841231LC':'0_2','M132841231RC':'0_2'}
idx={d['id']:d for d in json.load(open('../data/nac_index.json'))}
KM=1737.4*np.pi/180
def ell(lat0,lon0,a=6.0,b=4.5,az=64.4,n=180):
    t=np.linspace(0,2*np.pi,n); th=np.radians(az)
    x=a*np.cos(t)*np.cos(th)-b*np.sin(t)*np.sin(th); y=a*np.cos(t)*np.sin(th)+b*np.sin(t)*np.cos(th)
    return Path(np.c_[lat0+y/KM, lon0+x/KM])
g=np.mgrid[0.2:0.66:0.002, 358.15:358.6:0.002].reshape(2,-1).T
frames=[]
for fid,rule in RULE.items():
    o=json.load(open(f'../out/soft/{fid}_measure.json')); e=json.load(open(f'../out/soft/{fid}_ell.json'))
    m=json.load(open(f'../data/nac_soft/{fid}_ell.json')); d=idx[fid]
    ufrac=o.get('usable_area',e['area_km2'])/e['area_km2']
    r=o['table'][rule]['recovery']*ufrac
    n=m['line1']-m['line0']; la,lo=rawgeo(d,m,np.array([0,0,n,n]),np.array([0,m['ns'],m['ns'],0]))
    frames.append((fid,Path(np.c_[la,lo]),r))
    print(f"{fid}: inc {d['inc']:.0f} res {d['res']:.2f} rule {rule} recovery {o['table'][rule]['recovery']:.2f} usable {ufrac:.2f} -> effective {r:.2f}, reviewed candidates {o['table'][rule]['n']}")
for name,(la0,lo0) in {'tied':(0.414,358.352),'raw':(0.43,358.38)}.items():
    P=g[ell(la0,lo0).contains_points(g)]
    th=np.radians(64.4); dy=(P[:,0]-la0)*KM; dx=(P[:,1]-lo0)*KM
    u=dx*np.cos(th)+dy*np.sin(th); v=-dx*np.sin(th)+dy*np.cos(th); w=np.exp(-0.5*((u/2.0)**2+(v/1.5)**2))
    miss=np.ones(len(P)); cov=np.zeros(len(P))
    for fid,p,r in frames:
        ins=p.contains_points(P); miss[ins]*=(1-r); cov+=ins
    pd=1-miss
    print(f"{name} ellipse: covered by a reviewed 0.5 m low-sun frame {np.mean(cov>0):.2f} (prob-weighted {(w*(cov>0)).sum()/w.sum():.2f}); "
          f"P(detect) uniform {pd.mean():.2f}, prob-weighted {(pd*w).sum()/w.sum():.2f}")
