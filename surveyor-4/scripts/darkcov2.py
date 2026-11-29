"""Final coverage / P(detect) for the intact-lander search: low-sun scan (session 5) + mid-sun dark-spot search
(session 6: morning 26/31/44 deg; evening 33/35 deg). Per cell, independent looks combine as 1 - prod(1 - P).
Morning: P = 1-prod(1-r) over 31/26 deg frames if any cover the cell, else r(44 deg).
Evening, strict (two-image verdict only): cells seen by both 33 and 35 deg frames, P = r35 * r33(DV 0.05).
Evening, loose: also counts single-image review (33 deg only: r33 at DV 0; 35 deg only: r35)."""
import json, numpy as np
src=open('darkcov.py').read(); exec(src.split("MID=")[0])
MID=[(f,'31_26') for f in ['M1376461005LC','M1376461005RC','M1463249421RC']]+[(f,'44') for f in ['M1521794428LC','M1521794428RC']]
mid=[(f,grp,cells(f,'ell2'),rec(f)) for f,grp in MID]
E33=[(cells(f,'ell2'),rec(f,DV=0.0),rec(f)) for f in ['M137556956LC','M137556956RC']]; E35=[(cells(f,'ell2'),rec(f)) for f in ['M1356497185LC','M1356497185RC']]
print('recoveries: 33pm DV0',[round(e[1],2) for e in E33],'DV.05',[round(e[2],2) for e in E33],'| 35pm',[round(e[1],2) for e in E35])
LOW=[('M131657295RC','10_5'),('M132841231LC','0_2'),('M132841231RC','0_2')]; low=[]
for fid,rule in LOW:
    o=json.load(open(f'../out/soft/{fid}_ell2_measure.json')); e=json.load(open(f'../out/soft/{fid}_ell2.json')); low.append((cells(fid,'ell2',valid=False),o['table'][rule]['recovery']*o['usable_area']/e['area_km2']))
g=np.mgrid[0.0:0.8:G,358.1:358.7:G].reshape(2,-1).T+G/2; res={}
for name,(la0,lo0) in {'tied':(0.414,358.352),'raw':(0.43,358.38)}.items():
    P=g[ellipse(la0,lo0,6.0,4.5).contains_points(g)]; th=np.radians(64.4); dy=(P[:,0]-la0)*KM; dx=(P[:,1]-lo0)*KM
    u=dx*np.cos(th)+dy*np.sin(th); v=-dx*np.sin(th)+dy*np.cos(th); w=np.exp(-0.5*((u/2.0)**2+(v/1.5)**2)); W=lambda x:(x*w).sum()/w.sum()
    key=list(zip(np.floor(P[:,0]/G).astype(int).tolist(),np.floor(P[:,1]/G).astype(int).tolist())); inn=lambda cs: np.array([k in cs for k in key])
    m3=np.ones(len(P)); has3=np.zeros(len(P),bool); r44=np.zeros(len(P))
    for f,grp,cs,r in mid:
        i=inn(cs)
        if grp=='31_26': m3[i]*=(1-r); has3|=i
        else: r44[i]=np.maximum(r44[i],r)
    pm=np.where(has3,1-m3,r44)
    c33=np.zeros(len(P),bool); r33=np.zeros(len(P)); r33b=np.zeros(len(P)); c35=np.zeros(len(P),bool); r35=np.zeros(len(P))
    for cs,a,b in E33: i=inn(cs); c33|=i; r33[i]=np.maximum(r33[i],a); r33b[i]=np.maximum(r33b[i],b)
    for cs,a in E35: i=inn(cs); c35|=i; r35[i]=np.maximum(r35[i],a)
    pe_s=np.where(c33&c35,r35*r33b,0.0); pe_l=np.where(c33&c35,r35*r33b,np.where(c33,r33,np.where(c35,r35,0.0)))
    ml=np.ones(len(P)); covl=np.zeros(len(P),bool)
    for cs,r in low: i=inn(cs); ml[i]*=(1-r); covl|=i
    pl=1-ml; comb=lambda *ps: 1-np.prod([1-p for p in ps],axis=0)
    ps,pL=comb(pl,pm,pe_s),comb(pl,pm,pe_l); cov=covl|(pm>0)|c33|c35
    print(f'{name}: covered {cov.mean():.2f} (weighted {W(cov):.2f}); P(detect) low-sun {pl.mean():.2f}/{W(pl):.2f}, + morning {comb(pl,pm).mean():.2f}/{W(comb(pl,pm)):.2f}, + evening strict {ps.mean():.2f}/{W(ps):.2f}, + evening loose {pL.mean():.2f}/{W(pL):.2f}  (uniform/prob-weighted)')
    print(f'   evening-only cells (33 deg only, no morning/low-sun): {(c33&~c35&~(pm>0)&~covl).mean():.2f} of ellipse, weighted {W(c33&~c35&~(pm>0)&~covl):.2f}')
