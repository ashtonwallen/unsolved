"""Coverage and P(detect) of the mid-sun dark-spot search (morning 26/31/44 deg frames), alone and combined with the
session-5 low-sun scan (soft_pdet3 frames). Dark-spot rule q 0.98 + DV 0.05; recovery from darkinj injections.
Per cell: if a 31/26 deg frame covers it, P = 1 - prod(1 - r) over those (44 deg hits there were rejected unless they
also passed at 31/26); otherwise P = r of the 44 deg frame."""
import json, numpy as np
from softlib import *
exec(open('soft_pdet3.py').read().split('frames=[]')[0].split('import sys, json, numpy as np')[1])
def cells(fid,tag,valid=True):
    m=json.load(open(f'../data/nac_soft/{fid}_{tag}.json')); d=idx[fid]; gy,gx=np.mgrid[30:m['line1']-m['line0']-30:20,40:m['ns']-40:20]
    ok=np.ones(gy.shape,bool)
    if valid: A=np.load(f'../data/nac_soft/{fid}_{tag}.npy',mmap_mode='r'); v=np.asarray(A[gy,gx]); ok=(v>0)&(v<32000)&(v!=-32768)
    la,lo=rawgeo(d,m,gy,gx); la,lo=la[ok],lo[ok]; ins=E1.contains_points(np.c_[la,lo])|E2.contains_points(np.c_[la,lo])
    return set(zip(np.floor(la[ins]/G).astype(int).tolist(),np.floor(lo[ins]/G).astype(int).tolist()))
def rec(fid,q=0.98,DV=0.05):
    j=np.load(f'../out/soft/darkinj_{fid}.npz'); t=[np.nanquantile(j['v'],q)+DV,np.nanquantile(j['br'],q),np.nanquantile(j['tex'],q)]
    p=(j['v']<=t[0])&(j['br']<=t[1])&(j['tex']<=t[2])&(j['ann']>=0.92)&(j['area']<=30); return float(np.nansum(p)/len(p))
MID=[(f,'31_26') for f in ['M1376461005LC','M1376461005RC','M1463249421RC']]+[(f,'44') for f in ['M1521794428LC','M1521794428RC']]
mid=[(f,grp,cells(f,'ell2'),rec(f)) for f,grp in MID]
for f,grp,cs,r in mid: print(f'{f} ({grp}): {len(cs)} cells, recovery {r:.2f}')
LOW=[('M131657295RC','10_5'),('M132841231LC','0_2'),('M132841231RC','0_2')]
low=[]
for fid,rule in LOW:
    o=json.load(open(f'../out/soft/{fid}_ell2_measure.json')); e=json.load(open(f'../out/soft/{fid}_ell2.json'))
    low.append((cells(fid,'ell2',valid=False),o['table'][rule]['recovery']*o['usable_area']/e['area_km2']))
g=np.mgrid[0.0:0.8:G,358.1:358.7:G].reshape(2,-1).T+G/2
for name,(la0,lo0) in {'tied':(0.414,358.352),'raw':(0.43,358.38)}.items():
    P=g[ellipse(la0,lo0,6.0,4.5).contains_points(g)]; th=np.radians(64.4); dy=(P[:,0]-la0)*KM; dx=(P[:,1]-lo0)*KM
    u=dx*np.cos(th)+dy*np.sin(th); v=-dx*np.sin(th)+dy*np.cos(th); w=np.exp(-0.5*((u/2.0)**2+(v/1.5)**2))
    key=list(zip(np.floor(P[:,0]/G).astype(int).tolist(),np.floor(P[:,1]/G).astype(int).tolist()))
    m3=np.ones(len(P)); has3=np.zeros(len(P),bool); r44=np.zeros(len(P)); covm=np.zeros(len(P),bool)
    for f,grp,cs,r in mid:
        ins=np.array([k in cs for k in key]); covm|=ins
        if grp=='31_26': m3[ins]*=(1-r); has3|=ins
        else: r44[ins]=np.maximum(r44[ins],r)
    pm=np.where(has3,1-m3,r44)
    ml=np.ones(len(P)); covl=np.zeros(len(P),bool)
    for cs,r in low: ins=np.array([k in cs for k in key]); ml[ins]*=(1-r); covl|=ins
    pl=1-ml; pc=1-(1-pm)*(1-pl)
    W=lambda x:(x*w).sum()/w.sum()
    print(f'{name}: mid-sun covered {covm.mean():.2f} (weighted {W(covm):.2f}), P {pm.mean():.2f} / {W(pm):.2f} | low-sun P {pl.mean():.2f} / {W(pl):.2f} | combined covered {(covm|covl).mean():.2f} (weighted {W(covm|covl):.2f}), P {pc.mean():.2f} / {W(pc):.2f}')
