import json, numpy as np, sys
from matplotlib.path import Path
idx=json.load(open('../data/nac_index.json'))
la,lo=0.4742,358.5725
for d in sorted(idx,key=lambda d:d['date']):
    c=np.array(d['corners']); cc=c.mean(0); ang=np.arctan2(c[:,0]-cc[0],c[:,1]-cc[1]); p=Path(c[np.argsort(ang)])
    if p.contains_point((la,lo)) and d['res']<1.5:
        print(f"  {d['id']:16s} {d['date'][:10]} inc {d['inc']:5.1f} res {d['res']:.2f} naz {d['naz']:5.1f} {'morn' if d['morning'] else 'eve '} lon {c[:,1].min():.3f}-{c[:,1].max():.3f}")
