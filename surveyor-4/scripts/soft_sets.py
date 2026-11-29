import json, numpy as np
from matplotlib.path import Path
exec(open('scripts/soft_cover.py').read().split("idx=json.load")[0])
idx=json.load(open('data/nac_index.json'))
allc=np.vstack([d['corners'] for d in idx]); print('index bbox lat',allc[:,0].min(),allc[:,0].max(),'lon',allc[:,1].min(),allc[:,1].max())
def poly(d):
    c=np.array(d['corners']); cc=c.mean(0); ang=np.arctan2(c[:,0]-cc[0],c[:,1]-cc[1]); return Path(c[np.argsort(ang)])
for lo,hi,rmax in [(70,88,1.1),(55,88,1.1),(55,88,0.8),(0,20,1.1),(20,55,1.1)]:
    sel=[d for d in idx if lo<=d['inc']<=hi and d['res']<=rmax]
    cov=np.zeros(len(P),int)
    for d in sel: cov+=poly(d).contains_points(P)
    print(f'inc {lo}-{hi} res<={rmax}: {len(sel)} frames, union cover {np.mean(cov>0):.2f}, >=2 {np.mean(cov>=2):.2f}')
