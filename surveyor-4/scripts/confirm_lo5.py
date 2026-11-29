"""Second-epoch check: does each in-ellipse v2 candidate also show as a change in LO5 (Aug 1967) vs the same LO2 pre image?"""
import sys, json, numpy as np
from collections import defaultdict
sys.path.insert(0,'scripts')
from synth import crater_factor
from detectors2 import crater_z, albedo_z, templ
T5=[templ(crater_factor(D,inc=70.6),1.2) for D in (4,7,12)]
C=[c for c in json.load(open('out/cands_v2.json')) if c['in_ell']]
by=defaultdict(list)
for c in C: by[(c['tile'],c['pre'])].append(c)
pk=lambda m,y,x,r: float(m[max(0,y-r):y+r+1,max(0,x-r):x+r+1].max())
for (f,k),cs in by.items():
    d=np.load(f); y0,x0=map(int,f.split('t_')[1][:-4].split('_'))
    if '5114_H3' not in d.files:
        for c in cs: c['z5']=None
        continue
    v=(d[k+'_v']>0)&(d['5114_H3_v']>0); lo5=d['5114_H3'].astype(np.float32); pre=d[k]
    if v.sum()<20000:
        for c in cs: c['z5']=None
        continue
    z5,_=crater_z(lo5,pre,v,T5,sa=1.2); a5=albedo_z(lo5,pre,v)
    for c in cs:
        y,x=c['y']-y0,c['x']-x0
        if not v[y,x] or z5 is None or a5 is None: c['z5']=None; continue
        c['z5']=pk(z5,y,x,5) if c['kind']=='crater' else pk(c['sign']*a5,y,x,6)
json.dump(C,open('out/cands_v2_ell.json','w'))
for kind in ['crater','albedo']:
    E=[c for c in C if c['kind']==kind]; z=np.array([c['z5'] for c in E if c['z5'] is not None])
    print(kind,len(E),'with LO5',len(z),'z5>3:',int((z>3).sum()),'z5>5:',int((z>5).sum()),'median z5 %.2f'%np.median(z))
    for c in sorted([c for c in E if c['z5'] is not None],key=lambda c:-c['z5'])[:6]: print('  ',c['half'],c['y'],c['x'],c['pre'],'z %.1f z5 %.1f'%(c['score'],c['z5']),c.get('sign',''))
