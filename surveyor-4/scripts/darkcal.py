"""darkcal.py FID TAG rawstriprow rawcol: features of the dark spot at a known Surveyor 6 position and how many
spots in the strip are at least as dark, with and without compactness filters."""
import sys, json, numpy as np
from softlib import *
fid,tag,yr,xr=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
z=np.load(f'../out/soft/dark_{fid}_{tag}.npz'); m=json.load(open(f'../data/nac_soft/{fid}_{tag}.json')); m['mx']=is_mx(fid)
r,c=orient_rc(m,yr,xr); d=np.hypot(z['r']-r,z['c']-c)*z['res']; i=int(np.argmin(d))
v,an,ar,br,tx=z['v'][i],z['ann'][i],z['area'][i],z['br'][i],z['tex'][i]
print(f'{fid} S6 spot {d[i]:.1f} m from given position: ratio {v:.3f} annulus {an:.3f} dark area {ar:.1f} m2 bright {br:.2f} texture {tx:.3f}')
A=z['ap']; n=len(z['v'])
for lab,s in [('all',np.ones(n,bool)),('ann>=0.92',z['ann']>=0.92),('ann>=0.92 & area<=30',(z['ann']>=0.92)&(z['area']<=30)),('+ br<=S6+0.1 & tex<=S6*1.3',(z['ann']>=0.92)&(z['area']<=30)&(z['br']<=br+0.1)&(z['tex']<=tx*1.3))]:
    for dv in [0,0.05,0.10]:
        k=(s&(z['v']<=v+dv)).sum(); print(f'  {lab:22s} ratio <= S6+{dv:.2f}: {k} spots, {k/A:.2f}/km2 (padded usable {A:.1f} km2)')
