"""Which NAC frames cover the soft-landing ellipse and Surveyor 6."""
import json, numpy as np
from matplotlib.path import Path
KM=1737.4*np.pi/180
def ellipse(lat0,lon0,a=6.0,b=4.5,az=64.4,n=180):
    t=np.linspace(0,2*np.pi,n); th=np.radians(az)
    x=a*np.cos(t)*np.cos(th)-b*np.sin(t)*np.sin(th); y=a*np.cos(t)*np.sin(th)+b*np.sin(t)*np.cos(th)
    return np.c_[lat0+y/KM, lon0+x/KM]
SOFT_MOD=(0.414,358.352); SOFT_RAW=(0.43,358.38); S6=(0.4742,358.5725)
E1=ellipse(*SOFT_MOD); E2=ellipse(*SOFT_RAW)
# sample points inside union
g=np.mgrid[0.2:0.65:0.004, 358.15:358.6:0.004].reshape(2,-1).T
inu=Path(E1).contains_points(g)|Path(E2).contains_points(g)
P=g[inu]
idx=json.load(open('data/nac_index.json'))
rows=[]
for d in idx:
    c=np.array(d['corners'])
    # order corners around centroid
    cc=c.mean(0); ang=np.arctan2(c[:,0]-cc[0],c[:,1]-cc[1]); c=c[np.argsort(ang)]
    p=Path(c)
    f=p.contains_points(P).mean()
    s6=p.contains_point(S6)
    if f>0.01: rows.append((d['id'],d['date'].strip(),d['res'],d['inc'],d['emi'],round(d['ssaz'],0),round(f,2),s6))
rows.sort(key=lambda r:(r[0][:-2],r[0]))
for r in rows: print(*r)
print(len(rows),'frames; union area pts',len(P))
print('--- frames containing S6 (any coverage of ellipse) ---')
for d in idx:
    c=np.array(d['corners']); cc=c.mean(0); ang=np.arctan2(c[:,0]-cc[0],c[:,1]-cc[1]); c=c[np.argsort(ang)]
    if Path(c).contains_point(S6): print(d['id'],d['date'].strip(),d['res'],d['inc'],d['emi'])
